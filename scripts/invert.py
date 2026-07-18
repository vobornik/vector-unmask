#!/usr/bin/env python3
"""Gradient-guided (GCG/HotFlip-style) embedding inversion against BAAI/bge-m3.

No training phase — this is a per-target discrete optimization, unlike
Vec2Text's trained hypothesis+corrector models. Feasible here specifically
because bge-m3 is open-weight (white-box: we have gradients), unlike the
black-box APIs (e.g. OpenAI ada-002) Vec2Text was originally built for.

Algorithm (see README.md for the full writeup): start from a random
candidate token sequence, and repeat:
  1. Relax the candidate to one-hot vectors, run a forward pass, backprop the
     cosine-distance loss to the one-hot indicators -> a (length, vocab)
     gradient telling us, to first order, which token swap at which position
     would most reduce the loss.
  2. Take the top-k most promising (position, token) swaps per position.
  3. Actually evaluate (real forward pass, no gradient) a random batch of
     these candidate swaps, keep whichever swap most reduces the REAL loss
     (the gradient is only a first-order hint, not exact for a discrete swap).
  4. Repeat.

Plateau escape: pure greedy hill-climbing (only ever accept improving
swaps) provably gets stuck once no single-position swap from the current
gradient-suggested pool improves the loss — running more iterations alone
cannot fix this, since the gradient recomputed from an unchanged candidate
is identical. So the loop tracks a separate "current" (explorable) state
from the "best-ever" (monotonically improving, used for the final report):
if `current` hasn't improved on `best` for `--patience` iterations, a
handful of positions get randomly re-rolled (a small basin-hopping/
simulated-annealing-style kick) to escape the local optimum, while
`best-ever` is untouched by the kick.

Pooling: CLS-token + L2-normalize, confirmed against the FlagEmbedding
source (FlagOpen/FlagEmbedding, encoder_only/m3.py:
DEFAULT_POOLING_METHOD="cls", normalize_embeddings=True by default) —
matches this file's dense_embed_from_ids/_embeds exactly.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def dense_embed_from_ids(model, input_ids, attention_mask):
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    cls = out.last_hidden_state[:, 0]
    return F.normalize(cls, dim=-1)


def dense_embed_from_embeds(model, inputs_embeds, attention_mask):
    out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    cls = out.last_hidden_state[:, 0]
    return F.normalize(cls, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--target-text", default="Write one short sentence describing a sunny beach.")
    parser.add_argument("--length", type=int, default=None,
                         help="candidate sequence length in tokens (default: inferred from --target-text's own token count)")
    parser.add_argument("--iters", type=int, default=300, help="hard cap on iterations (the search may stop earlier, see --target-cos-sim)")
    parser.add_argument("--target-cos-sim", type=float, default=0.90,
                         help="stop early once best cosine similarity reaches this value; 0 disables early stop")
    parser.add_argument("--results-dir", default="/data", help="directory to write the JSON results/progress log into")
    parser.add_argument("--topk", type=int, default=64, help="how many top gradient candidates to keep per position")
    parser.add_argument("--batch", type=int, default=32, help="how many swaps to actually try per iteration")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=30,
                         help="iterations without improving 'best' before a kick (restart a few positions)")
    parser.add_argument("--kick-positions", type=int, default=2,
                         help="how many positions to randomly reinitialize on a kick (outside the gradient, full vocab)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)  # gradients only w.r.t. input, not weights
    embed_matrix = model.get_input_embeddings().weight  # (V, d)
    vocab_size = embed_matrix.shape[0]

    target_inputs = tok(args.target_text, return_tensors="pt").to(args.device)
    with torch.no_grad():
        target_embed = dense_embed_from_ids(model, **target_inputs)

    special_ids = set(tok.all_special_ids)

    if args.length is None:
        target_ids = target_inputs["input_ids"][0].tolist()
        args.length = sum(1 for tid in target_ids if tid not in special_ids)
        print(f"--length not set, inferred {args.length} tokens from --target-text")

    vocab_ids = [i for i in range(vocab_size) if i not in special_ids]
    candidate = torch.tensor(
        [vocab_ids[i] for i in torch.randint(0, len(vocab_ids), (args.length,))],
        device=args.device,
    )

    def loss_for(ids_1d: torch.Tensor) -> float:
        ids = ids_1d.unsqueeze(0)
        mask = torch.ones_like(ids)
        with torch.no_grad():
            emb = dense_embed_from_ids(model, ids, mask)
        return (1 - F.cosine_similarity(emb, target_embed).squeeze()).item()

    current_loss = loss_for(candidate)
    best_candidate, best_loss = candidate.clone(), current_loss
    since_progress = 0  # iterations since `current` itself last improved (kick trigger)
    mask = torch.ones(1, args.length, device=args.device)

    history = []  # [{"iter": int, "best_cos_sim": float}, ...] — progression log

    def record(step_):
        history.append({"iter": step_, "best_cos_sim": round(1 - best_loss, 4)})

    final_step = 0
    for step in range(args.iters):
        final_step = step
        one_hot = F.one_hot(candidate, vocab_size).float()
        one_hot.requires_grad_(True)
        input_embeds = (one_hot @ embed_matrix).unsqueeze(0)  # (1, length, d)
        cur_embed = dense_embed_from_embeds(model, input_embeds, mask)
        loss = 1 - F.cosine_similarity(cur_embed, target_embed).squeeze()
        loss.backward()
        grad = one_hot.grad  # (length, V) — more negative = swap would reduce loss more

        topk_per_pos = (-grad).topk(args.topk, dim=-1).indices  # (length, topk)

        loss_before_batch = current_loss
        for _ in range(args.batch):
            pos = torch.randint(0, args.length, (1,)).item()
            new_token = topk_per_pos[pos, torch.randint(0, args.topk, (1,)).item()]
            trial = candidate.clone()
            trial[pos] = new_token
            trial_loss = loss_for(trial)
            if trial_loss < current_loss:
                current_loss, candidate = trial_loss, trial

        # Kick trigger tracks whether the SEARCH is stuck (current found no improving
        # swap this iteration), not whether it has beaten the all-time best — those are
        # different things. Tying the kick to `best` kicks off a recovering `current`
        # before it gets a chance to catch back up, since it hasn't beaten the
        # pre-kick record yet even while it's making steady progress.
        if current_loss < loss_before_batch - 1e-6:
            since_progress = 0
        else:
            since_progress += 1

        if current_loss < best_loss - 1e-6:
            best_loss, best_candidate = current_loss, candidate.clone()

        if since_progress >= args.patience:
            kick_pos = torch.randperm(args.length)[: args.kick_positions]
            for pos in kick_pos.tolist():
                candidate[pos] = vocab_ids[torch.randint(0, len(vocab_ids), (1,)).item()]
            current_loss = loss_for(candidate)
            since_progress = 0
            print(f"[{step:4d}] plateau -> kicked positions {kick_pos.tolist()} (best stays loss={best_loss:.4f})")

        if step % args.log_every == 0 or step == args.iters - 1:
            print(f"[{step:4d}] best_loss={best_loss:.4f} best_cos_sim={1 - best_loss:.4f}"
                  f"  current_cos_sim={1 - current_loss:.4f}  best_text={tok.decode(best_candidate)!r}")
            record(step)

        if args.target_cos_sim > 0 and (1 - best_loss) >= args.target_cos_sim:
            record(step)
            print(f"\n[{step:4d}] target cosine similarity {args.target_cos_sim:.3f} reached — stopping early.")
            break

    reached_target = args.target_cos_sim > 0 and (1 - best_loss) >= args.target_cos_sim
    final_cos_sim = round(1 - best_loss, 4)

    print("\n=== final reconstruction (best found, not necessarily the last one) ===")
    print("target:        ", repr(args.target_text))
    print("reconstruction:", repr(tok.decode(best_candidate)))
    print("cosine similarity:", final_cos_sim)
    print("stopped because:", "target reached" if reached_target else "max iterations reached")
    print("progression:   ", " -> ".join(f"{h['best_cos_sim']:.2f}/{h['iter']}" for h in history))

    results = {
        "model": args.model,
        "target_text": args.target_text,
        "target_cos_sim": args.target_cos_sim,
        "max_iters": args.iters,
        "iters_used": final_step,
        "reached_target": reached_target,
        "final_cos_sim": final_cos_sim,
        "reconstruction": tok.decode(best_candidate),
        "progression": history,
    }
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"result_{int(time.time())}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("results written to:", out_path)


if __name__ == "__main__":
    main()
