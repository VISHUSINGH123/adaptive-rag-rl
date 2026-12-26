"""Adaptive-RAG-RL: Learned step-by-step retrieval policy for multi-hop QA."""

import os

# Avoid hf_xet stalled transfers on Windows networks; falls back to reliable HTTPS streaming
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

__version__ = "0.1.0"

