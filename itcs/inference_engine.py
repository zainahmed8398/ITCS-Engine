"""
InferenceEngine — The sole interface between strategies and the LLM.

Wraps HuggingFace Transformers ``AutoModelForCausalLM`` + ``AutoTokenizer``
and exposes generation methods that return :class:`Candidate` objects.

Supports:
- CPU and CUDA (GPU) execution
- Loading from HuggingFace Hub (downloads) or from a local directory
- Standard generation, generation with logits, text scoring, and
  next-token logit retrieval
"""

from __future__ import annotations

import logging
import os
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from itcs.candidate import Candidate

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Thin, opinionated wrapper around a HuggingFace causal-LM.

    Args:
        model_name_or_path: A HuggingFace Hub model ID (e.g.
            ``"microsoft/phi-2"``) **or** an absolute / relative path to a
            local directory that already contains model weights.  The engine
            detects which case applies automatically.
        device: Target device — ``"cpu"``, ``"cuda"``, ``"cuda:0"``, or
            ``"auto"`` (picks CUDA when available, else CPU).
        dtype: Torch dtype — ``"float32"``, ``"float16"``, ``"bfloat16"``,
            or ``"auto"`` (float16 on CUDA, float32 on CPU).
        trust_remote_code: Passed through to ``from_pretrained``.
        max_new_tokens: Default cap on generated tokens.  Can be
            overridden per call.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
        max_new_tokens: int = 512,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.max_new_tokens = max_new_tokens

        # ---- resolve device ------------------------------------------------
        self.device = self._resolve_device(device)

        # ---- resolve dtype --------------------------------------------------
        self.dtype = self._resolve_dtype(dtype, self.device)

        # ---- detect local vs remote ----------------------------------------
        is_local = os.path.isdir(model_name_or_path)
        source = "local path" if is_local else "HuggingFace Hub"
        logger.info(
            "Loading model from %s: %s  (device=%s, dtype=%s)",
            source,
            model_name_or_path,
            self.device,
            self.dtype,
        )

        # ---- load tokenizer ------------------------------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            local_files_only=is_local,
        )
        # Guarantee a pad token exists (many causal-LM tokenizers omit it)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # ---- load model -----------------------------------------------------
        model_kwargs: dict = {
            "torch_dtype": self.dtype,
            "trust_remote_code": trust_remote_code,
            "local_files_only": is_local,
        }
        # Use device_map only on CUDA to enable automatic shard placement;
        # on CPU we simply move the model after loading.
        if self.device.type == torch.device("cuda").type:
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = None

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **model_kwargs,
        )

        # If CPU, ensure the model is on CPU (device_map=None already does
        # this but be explicit).
        if self.device.type == torch.device("cpu").type:
            self.model = self.model.to(self.device)

        self.model.eval()
        logger.info("Model loaded successfully.")

    # ==================================================================
    # Public generation API
    # ==================================================================

    def generate(
        self,
        prompt: str,
        n: int = 1,
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        max_new_tokens: int | None = None,
        stop_sequences: Sequence[str] | None = None,
    ) -> list[Candidate]:
        """Generate *n* completions and return :class:`Candidate` objects.

        Each candidate is populated with ``text``, ``tokens``, and
        ``log_probs``.  ``token_logits`` is **not** populated (use
        :meth:`generate_with_logits` when you need raw logits).

        Args:
            prompt: The input prompt.
            n: Number of completions to generate.
            temperature: Sampling temperature (>0).  1.0 = unmodified.
            top_p: Nucleus-sampling threshold.  1.0 = disabled.
            top_k: Top-k sampling.  0 = disabled.
            max_new_tokens: Override for ``self.max_new_tokens``.
            stop_sequences: Optional strings that terminate generation.

        Returns:
            A list of *n* :class:`Candidate` instances.
        """
        return self._generate_impl(
            prompt=prompt,
            n=n,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            stop_sequences=stop_sequences,
            return_logits=False,
        )

    def generate_with_logits(
        self,
        prompt: str,
        n: int = 1,
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        max_new_tokens: int | None = None,
    ) -> list[Candidate]:
        """Like :meth:`generate` but also populates ``token_logits``.

        More memory-intensive — use only when strategies require raw
        logit vectors (e.g. Beam Search, MCTS).
        """
        return self._generate_impl(
            prompt=prompt,
            n=n,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            stop_sequences=None,
            return_logits=True,
        )

    def score_text(self, prompt: str, text: str) -> float:
        """Compute the total log-probability of *text* as a continuation
        of *prompt*.

        Performs a single forward pass over the concatenated sequence and
        sums the log-probs of the continuation tokens.

        Args:
            prompt: The conditioning prefix.
            text: The continuation to score.

        Returns:
            Total log-probability (negative; higher = more likely).
        """
        full_text = prompt + text
        encoding = self.tokenizer(
            full_text,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device)

        prompt_encoding = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = prompt_encoding.input_ids.shape[1]

        with torch.no_grad():
            outputs = self.model(**encoding)

        # outputs.logits shape: (1, seq_len, vocab_size)
        logits = outputs.logits[0]  # (seq_len, vocab_size)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

        # Score only the continuation tokens.
        # For position i, the model predicts token at position i+1.
        # So for continuation starting at prompt_len, we look at logits
        # at positions [prompt_len-1 .. seq_len-2] predicting tokens at
        # positions [prompt_len .. seq_len-1].
        input_ids = encoding.input_ids[0]
        total_log_prob = 0.0
        for i in range(prompt_len, len(input_ids)):
            token_id = input_ids[i].item()
            total_log_prob += log_probs[i - 1, token_id].item()

        return total_log_prob

    def get_next_token_logits(self, context: str) -> torch.Tensor:
        """Return the raw logit vector for the next token position.

        Args:
            context: The full context string (prompt + partial
                generation so far).

        Returns:
            A 1-D tensor of shape ``(vocab_size,)`` — unnormalized
            logits for the next token.
        """
        encoding = self.tokenizer(
            context,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoding)

        # Return logits at the last position
        return outputs.logits[0, -1, :].cpu()

    def chat(self, prompt: str, max_new_tokens: int | None = None) -> str:
        """Convenience method — single greedy generation.

        Useful for quick interaction, debugging, and the
        :class:`SelfJudgeVerifier`.
        """
        candidates = self.generate(
            prompt,
            n=1,
            temperature=1.0,
            top_p=1.0,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
        )
        return candidates[0].text

    # ==================================================================
    # Internals
    # ==================================================================

    def _generate_impl(
        self,
        prompt: str,
        n: int,
        temperature: float,
        top_p: float,
        top_k: int,
        max_new_tokens: int,
        stop_sequences: Sequence[str] | None,
        return_logits: bool,
    ) -> list[Candidate]:
        """Core generation logic shared by public methods."""
        encoding = self.tokenizer(
            prompt,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device)

        prompt_length = encoding.input_ids.shape[1]

        # Build generation config
        do_sample = temperature != 1.0 or top_p < 1.0 or top_k > 0
        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_return_sequences": n,
            "output_scores": True,
            "return_dict_in_generate": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            if top_k > 0:
                gen_kwargs["top_k"] = top_k

        # Handle stop sequences via stopping criteria
        if stop_sequences:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class StopOnSequences(StoppingCriteria):
                def __init__(self, stop_seqs: Sequence[str], tokenizer):
                    self.stop_seqs = stop_seqs
                    self.tokenizer = tokenizer

                def __call__(self, input_ids, scores, **kwargs):
                    # Check the last generated text for any stop sequence
                    for seq_ids in input_ids:
                        generated = self.tokenizer.decode(
                            seq_ids[prompt_length:],
                            skip_special_tokens=True,
                        )
                        if any(s in generated for s in self.stop_seqs):
                            return True
                    return False

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [StopOnSequences(stop_sequences, self.tokenizer)]
            )

        # Expand input_ids for n > 1
        input_ids = encoding.input_ids
        attention_mask = encoding.attention_mask
        if n > 1:
            input_ids = input_ids.expand(n, -1)
            attention_mask = attention_mask.expand(n, -1)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

        # ---- Build Candidate objects ----------------------------------------
        # outputs.sequences: (n, prompt_len + generated_len)
        # outputs.scores: tuple of (n, vocab_size) tensors, one per step
        generated_sequences = outputs.sequences[:, prompt_length:]
        scores_per_step = outputs.scores  # tuple of tensors

        candidates: list[Candidate] = []

        for seq_idx in range(n):
            # Token IDs for this candidate
            seq_token_ids = generated_sequences[seq_idx]
            # Remove padding
            if self.tokenizer.eos_token_id is not None:
                eos_positions = (seq_token_ids == self.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_positions) > 0:
                    seq_token_ids = seq_token_ids[: eos_positions[0] + 1]

            token_list = seq_token_ids.tolist()
            num_gen_tokens = len(token_list)

            # Decode text
            text = self.tokenizer.decode(seq_token_ids, skip_special_tokens=True)

            # Trim stop sequences from text if present
            if stop_sequences:
                for stop_seq in stop_sequences:
                    stop_idx = text.find(stop_seq)
                    if stop_idx != -1:
                        text = text[:stop_idx]

            # Per-token log-probabilities of the chosen tokens
            log_prob_list: list[float] = []
            logit_list: list[list[float]] | None = [] if return_logits else None

            for step_idx in range(min(num_gen_tokens, len(scores_per_step))):
                step_logits = scores_per_step[step_idx][seq_idx]  # (vocab_size,)
                step_log_probs = torch.nn.functional.log_softmax(
                    step_logits, dim=-1
                )
                chosen_token = token_list[step_idx]
                log_prob_list.append(step_log_probs[chosen_token].item())

                if return_logits and logit_list is not None:
                    logit_list.append(step_logits.cpu().tolist())

            candidates.append(
                Candidate(
                    text=text,
                    prompt=prompt,
                    tokens=token_list,
                    token_logits=logit_list,
                    log_probs=log_prob_list if log_prob_list else None,
                    reward=None,
                    metadata={},
                )
            )

        return candidates

    # ------------------------------------------------------------------
    # Device / dtype helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        return torch.device(device)

    @staticmethod
    def _resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
        mapping = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype in mapping:
            return mapping[dtype]
        # "auto" — float16 on CUDA, float32 on CPU
        if device.type == "cuda":
            return torch.float16
        return torch.float32

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        """Vocabulary size of the loaded model."""
        return self.model.config.vocab_size

    def __repr__(self) -> str:
        return (
            f"InferenceEngine("
            f"model={self.model_name_or_path!r}, "
            f"device={self.device}, "
            f"dtype={self.dtype})"
        )
