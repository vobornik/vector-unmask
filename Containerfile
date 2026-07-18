# Minimal white-box torch+transformers image for gradient-guided embedding
# inversion against BAAI/bge-m3. No vLLM needed here — vLLM's serving API
# gives no gradient access, and we need gradients (see scripts/invert.py).
# Reusing a plain pytorch base keeps this much smaller than vllm-openai (~18.8 GB).
FROM docker.io/pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime

RUN pip install --no-cache-dir transformers accelerate
