"""Open-LLM generator wrapper (default: Qwen/Qwen2.5-1.5B-Instruct) with token log-prob confidence.

Every generation and query-rewrite call is persisted to DiskCache keyed by
(model_name, question, ordered_chunk_ids) so RL training never re-runs the LLM
for visited states.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk
from adaptive_rag_rl.utils.cache import DiskCache


@dataclass
class GenerationResult:
    """Answer string plus token-level log-probability confidence signal."""

    answer: str
    mean_logprob: float
    confidence: float        # exp(clipped mean_logprob) in (0, 1]
    from_cache: bool


def _clean_short_answer(raw_text: str) -> str:
    """Post-process chat output to extract a concise HotpotQA-style short span answer."""
    text = raw_text.strip()
    # Take first non-empty line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "unknown"
    ans = lines[0]

    # Strip common prefixes emitted by small instruction models
    ans = re.sub(
        r"^(final\s+answer|short\s+answer|the\s+answer\s+is|answer)\s*[:\-]\s*",
        "",
        ans,
        flags=re.IGNORECASE,
    ).strip()

    # Strip wrapping quotes and trailing period
    ans = ans.strip("\"'` ")
    if ans.endswith(".") and ans.count(".") == 1:
        ans = ans[:-1].strip()
    return ans if ans else "unknown"


def _clean_rewritten_query(raw_text: str, fallback_question: str) -> str:
    text = raw_text.strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return fallback_question
    q = lines[0]
    q = re.sub(
        r"^(search\s+query|follow[\-\s]?up\s+query|rewritten\s+query|query)\s*[:\-]\s*",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip("\"'` ")
    return q if len(q) >= 4 else fallback_question


class OpenLLMGenerator:
    """HuggingFace causal LM wrapper returning answers, mean token log-probs, and query rewrites."""

    def __init__(
        self,
        cache: DiskCache,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens_answer: int = 32,
        max_new_tokens_rewrite: int = 36,
        max_context_chunks: int = 10,
    ) -> None:
        self.cache = cache
        self.model_name = model_name
        self.max_new_tokens_answer = max_new_tokens_answer
        self.max_new_tokens_rewrite = max_new_tokens_rewrite
        self.max_context_chunks = max_context_chunks

        self.device = self._resolve_device(device)
        self.torch_dtype = self._resolve_dtype(dtype, self.device)

        self._tokenizer = None
        self._model = None

        # Live runtime call counters (distinct from cache hits; tracks actual forward passes)
        self.actual_llm_calls = 0

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    @staticmethod
    def _resolve_dtype(dtype: str, device: str) -> torch.dtype:
        if dtype == "auto":
            if device.startswith("cuda"):
                return (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
            return torch.float32
        mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return mapping.get(dtype, torch.float32)

    def _ensure_loaded(self) -> None:
        """Lazy-load model weights only when a cache miss requires an actual forward pass."""
        if self._model is not None and self._tokenizer is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
        )
        self._model.to(self.device)
        self._model.eval()
        if self.device == "cpu":
            # Improve multi-core CPU inference throughput
            torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    def _build_qa_messages(
        self, question: str, chunks: list[ParagraphChunk]
    ) -> list[dict[str, str]]:
        if chunks:
            ctx_lines = [
                f"[{i + 1}] {c.title}: {c.text}"
                for i, c in enumerate(chunks[: self.max_context_chunks])
            ]
            ctx_block = "\n".join(ctx_lines)
            system_msg = (
                "Answer the question using ONLY the provided context paragraphs. "
                "Respond with ONLY the exact short answer phrase (1 to 5 words, or 'yes' or 'no'). "
                "Do not write a full sentence."
            )
            user_msg = (
                f"Context:\n{ctx_block}\n\n"
                f"Question: {question}\n"
                f"Concise answer (1-5 words only):"
            )
        else:
            system_msg = (
                "Answer the question concisely from your knowledge. "
                "Respond with ONLY the exact short answer phrase (1 to 5 words, or 'yes' or 'no'). "
                "Do not write a full sentence."
            )
            user_msg = (
                f"Question: {question}\n"
                f"Concise answer (1-5 words only):"
            )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    def _build_rewrite_messages(
        self,
        question: str,
        chunks: list[ParagraphChunk],
        draft_answer: str | None = None,
    ) -> list[dict[str, str]]:
        system_msg = (
            "You rewrite multi-hop questions into a concise search query to retrieve the "
            "MISSING bridge fact or entity not yet covered in the retrieved notes. "
            "Output ONLY a single search query line (5 to 12 words), no quotes or explanation."
        )
        if chunks:
            snippets = [
                f"- {c.title}: {c.text[:220]}"
                for c in chunks[: min(5, self.max_context_chunks)]
            ]
            notes = "\n".join(snippets)
            draft_line = f"\nCurrent tentative answer: {draft_answer}" if draft_answer else ""
            user_msg = (
                f"Original question: {question}\n"
                f"Retrieved notes so far:\n{notes}{draft_line}\n\n"
                f"Follow-up search query for the missing hop:"
            )
        else:
            user_msg = (
                f"Original question: {question}\n"
                f"Concise keyword search query:"
            )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    @torch.inference_mode()
    def _run_chat_generation(
        self, messages: list[dict[str, str]], max_new_tokens: int
    ) -> tuple[str, float]:
        """Run greedy decoding and return (generated_text, mean_token_logprob)."""
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        outputs = self._model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self._tokenizer.pad_token_id,
        )
        self.actual_llm_calls += 1

        gen_ids = outputs.sequences[0, prompt_len:]
        scores = outputs.scores  # tuple of (1, vocab_size) logits per generated step

        eos_ids = set()
        if self._tokenizer.eos_token_id is not None:
            if isinstance(self._tokenizer.eos_token_id, int):
                eos_ids.add(self._tokenizer.eos_token_id)
            else:
                eos_ids.update(self._tokenizer.eos_token_id)
        if self._tokenizer.pad_token_id is not None:
            eos_ids.add(int(self._tokenizer.pad_token_id))

        token_logprobs: list[float] = []
        for step_idx, step_logits in enumerate(scores):
            if step_idx >= len(gen_ids):
                break
            tok_id = int(gen_ids[step_idx].item())
            if tok_id in eos_ids and step_idx > 0:
                break
            log_probs = F.log_softmax(step_logits[0].float(), dim=-1)
            token_logprobs.append(float(log_probs[tok_id].item()))
            # Stop confidence accumulation at newline if short answer finished on line 1
            tok_str = self._tokenizer.decode([tok_id])
            if "\n" in tok_str and len(token_logprobs) >= 2:
                break

        mean_lp = (
            float(sum(token_logprobs) / len(token_logprobs))
            if token_logprobs
            else -5.0
        )
        decoded = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return decoded, mean_lp

    def generate_answer(
        self, question: str, chunks: list[ParagraphChunk]
    ) -> GenerationResult:
        """Generate answer + token log-prob confidence, backed by persistent DiskCache."""
        used_chunks = chunks[: self.max_context_chunks]
        ordered_cids = [c.chunk_id for c in used_chunks]
        norm_q = " ".join(question.strip().split())

        key = DiskCache.make_key(
            "generate_answer",
            model=self.model_name,
            question=norm_q,
            chunk_ids=ordered_cids,
            max_tokens=self.max_new_tokens_answer,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return GenerationResult(
                answer=str(cached["answer"]),
                mean_logprob=float(cached["mean_logprob"]),
                confidence=float(cached["confidence"]),
                from_cache=True,
            )

        messages = self._build_qa_messages(norm_q, used_chunks)
        raw_text, mean_lp = self._run_chat_generation(
            messages, max_new_tokens=self.max_new_tokens_answer
        )
        answer = _clean_short_answer(raw_text)
        clipped_lp = max(min(mean_lp, 0.0), -10.0)
        confidence = float(math.exp(clipped_lp))

        payload = {
            "answer": answer,
            "mean_logprob": float(mean_lp),
            "confidence": confidence,
        }
        self.cache.set(key, payload, namespace="generate_answer")
        return GenerationResult(
            answer=answer,
            mean_logprob=float(mean_lp),
            confidence=confidence,
            from_cache=False,
        )

    def rewrite_query(
        self,
        question: str,
        chunks: list[ParagraphChunk],
        draft_answer: str | None = None,
    ) -> tuple[str, bool]:
        """Generate a multi-hop follow-up search query, returning (query, from_cache)."""
        used_chunks = chunks[: min(5, self.max_context_chunks)]
        ordered_cids = [c.chunk_id for c in used_chunks]
        norm_q = " ".join(question.strip().split())

        key = DiskCache.make_key(
            "rewrite_query",
            model=self.model_name,
            question=norm_q,
            chunk_ids=ordered_cids,
            max_tokens=self.max_new_tokens_rewrite,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return str(cached["query"]), True

        messages = self._build_rewrite_messages(norm_q, used_chunks, draft_answer)
        raw_text, _ = self._run_chat_generation(
            messages, max_new_tokens=self.max_new_tokens_rewrite
        )
        rewritten = _clean_rewritten_query(raw_text, fallback_question=norm_q)
        self.cache.set(key, {"query": rewritten}, namespace="rewrite_query")
        return rewritten, False
