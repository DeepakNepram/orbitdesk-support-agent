"""Local Hugging Face model loading, behind a swappable interface.

Everything the graph needs from a model is expressed by the ``ModelRegistry``
protocol: embed, rerank, generate. The graph depends on the protocol, never on
transformers directly. That indirection is what allows ``tests/test_routing.py``
to drive the entire graph with deterministic stubs -- no downloads, no GPU, and
no assertions about model wording.

All three models are loaded from the local Hugging Face cache at a pinned
revision. Nothing here contacts a hosted inference API.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from . import config
from .config import ModelSpec

log = logging.getLogger("orbitdesk.models")


@runtime_checkable
class ModelRegistry(Protocol):
    """The complete surface the graph uses to reach a model."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape ``(len(texts), dim)``."""

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Return one cross-encoder relevance logit per passage."""

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> str:
        """Run the local causal LM over a chat-formatted message list."""

    def describe(self) -> dict[str, Any]:
        """Model identities, devices and measured load times, for the report."""


class LocalModelRegistry:
    """Lazily loads the three local models and records how long each took.

    Lazy loading is deliberate: an out-of-scope question is answered by
    deterministic rules alone, so the 3 GB generator never has to touch the GPU
    for that route. The timings this class collects are what the README's
    latency table is built from.
    """

    def __init__(self, device: str | None = None, *, generator_spec: ModelSpec | None = None):
        self.device = config.resolve_device(device)
        self.generator_spec = generator_spec or config.GENERATOR_MODEL
        self.embedding_spec = config.EMBEDDING_MODEL
        self.reranker_spec = config.RERANKER_MODEL

        self._embedder = None
        self._reranker = None
        self._tokenizer = None
        self._generator = None

        self.load_times_s: dict[str, float] = {}
        self.generator_device: str | None = None
        self.notes: list[str] = []

        # Local-only by default. Downloads, when explicitly permitted, need the
        # OS trust store on TLS-intercepting networks.
        self.local_files_only = config.local_files_only()
        if not self.local_files_only:
            config.enable_os_trust_store()

    def _hub_kwargs(self) -> dict[str, Any]:
        """Loading options shared by all three models."""
        return {"local_files_only": self.local_files_only}

    @staticmethod
    def _explain_missing(spec: ModelSpec, exc: Exception) -> RuntimeError:
        return RuntimeError(
            f"Could not load {spec.repo_id} at revision {spec.revision} from the "
            f"local Hugging Face cache ({type(exc).__name__}: {exc}). "
            "Run 'python scripts/prefetch_models.py' once with network access to "
            "download and pin the models, then retry."
        )

    # -- loading -----------------------------------------------------------

    def _load_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            start = time.perf_counter()
            try:
                self._embedder = SentenceTransformer(
                    self.embedding_spec.repo_id,
                    revision=self.embedding_spec.revision,
                    device="cpu",  # 22M params; CPU keeps VRAM free for the LLM
                    **self._hub_kwargs(),
                )
            except Exception as exc:  # noqa: BLE001
                raise self._explain_missing(self.embedding_spec, exc) from exc
            self.load_times_s["embedding"] = time.perf_counter() - start
            log.info(
                "loaded embedding model %s on cpu in %.2fs",
                self.embedding_spec.label,
                self.load_times_s["embedding"],
            )
        return self._embedder

    def _load_reranker(self):
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder

            start = time.perf_counter()
            try:
                self._reranker = CrossEncoder(
                    self.reranker_spec.repo_id,
                    revision=self.reranker_spec.revision,
                    device="cpu",
                    max_length=512,
                    # sentence-transformers defaults to Sigmoid for single-label
                    # cross-encoders. We want the raw logit so that retrieval.py
                    # owns the logit-to-relevance mapping and the thresholds in
                    # config.py mean the same thing across library versions.
                    activation_fn=torch.nn.Identity(),
                    **self._hub_kwargs(),
                )
            except Exception as exc:  # noqa: BLE001
                raise self._explain_missing(self.reranker_spec, exc) from exc
            self.load_times_s["reranker"] = time.perf_counter() - start
            log.info(
                "loaded reranker %s on cpu in %.2fs",
                self.reranker_spec.label,
                self.load_times_s["reranker"],
            )
        return self._reranker

    def _choose_generator_device(self) -> str:
        """Refuse to start a load that will not fit, rather than OOM mid-run."""
        if self.device != "cuda":
            return "cpu"
        vram = config.available_vram_gib()
        if vram < config.GENERATOR_VRAM_REQUIREMENT_GIB:
            note = (
                f"{vram:.1f} GiB VRAM detected, below the "
                f"{config.GENERATOR_VRAM_REQUIREMENT_GIB} GiB needed for "
                f"{self.generator_spec.repo_id} in fp16"
            )
            self.notes.append(note)
            log.warning("%s -- attempting GPU load anyway with a CPU fallback", note)
        return "cuda"

    def _load_generator(self):
        if self._generator is not None:
            return self._tokenizer, self._generator

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target = self._choose_generator_device()
        start = time.perf_counter()

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.generator_spec.repo_id,
                revision=self.generator_spec.revision,
                **self._hub_kwargs(),
            )
        except Exception as exc:  # noqa: BLE001
            raise self._explain_missing(self.generator_spec, exc) from exc

        # transformers 5.x renamed ``torch_dtype`` to ``dtype``. Selecting the
        # keyword by major version keeps this loadable on both lines.
        import transformers

        dtype_kwarg = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"

        def _pick_dtype(device: str):
            """Qwen2.5 is trained in bfloat16 and is not numerically safe in fp16.

            Running it as float16 produces fluent-looking output that degenerates
            into unrelated tokens partway through a longer generation -- the
            activations overflow fp16's narrow exponent range. bfloat16 has the
            same 8-bit exponent as float32, costs the same 2 bytes per weight,
            and is supported on Ampere and later. CPU keeps float32 because
            bfloat16 matmul on CPU is slower than the memory saving is worth.
            """
            if device != "cuda":
                return torch.float32
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            self.notes.append(
                "GPU lacks bfloat16 support; using float16, which can destabilise "
                "Qwen2.5 on long generations"
            )
            return torch.float16

        def _load_on(device: str):
            kwargs = {
                "revision": self.generator_spec.revision,
                "low_cpu_mem_usage": True,
                dtype_kwarg: _pick_dtype(device),
                **self._hub_kwargs(),
            }
            return AutoModelForCausalLM.from_pretrained(
                self.generator_spec.repo_id, **kwargs
            ).to(device)

        try:
            self._generator = _load_on(target)
            self.generator_device = target
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            # A 4 GB laptop GPU is genuinely marginal for a 1.5B model in fp16
            # once the display server has taken its share. Degrade instead of
            # crashing: the assignment values a working pipeline over speed.
            if target != "cuda":
                raise
            torch.cuda.empty_cache()
            note = f"CUDA load failed ({type(exc).__name__}); falling back to CPU"
            self.notes.append(note)
            log.warning(note)
            self._generator = _load_on("cpu")
            self.generator_device = "cpu"

        self._generator.eval()
        self.load_times_s["generator"] = time.perf_counter() - start
        log.info(
            "loaded generator %s on %s in %.2fs",
            self.generator_spec.label,
            self.generator_device,
            self.load_times_s["generator"],
        )
        return self._tokenizer, self._generator

    def warmup(self) -> dict[str, float]:
        """Load every model up front and return the measured load times.

        Called by the CLI before timing a run so that the reported per-question
        latency measures inference rather than a one-off disk read.
        """
        self._load_embedder()
        self._load_reranker()
        self._load_generator()
        return dict(self.load_times_s)

    # -- inference ---------------------------------------------------------

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors = self._load_embedder().encode(
            texts,
            normalize_embeddings=True,  # cosine similarity becomes a dot product
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vectors, dtype=np.float32)

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self._load_reranker().predict(
            [(query, passage) for passage in passages],
            show_progress_bar=False,
        )
        return [float(s) for s in np.atleast_1d(scores)]

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> str:
        import torch

        tokenizer, model = self._load_generator()
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=config.MAX_INPUT_TOKENS,
        ).to(model.device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=config.DO_SAMPLE,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        completion = output[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(completion, skip_special_tokens=True).strip()

    # -- reporting ---------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        return {
            "embedding": {
                "repo_id": self.embedding_spec.repo_id,
                "revision": self.embedding_spec.revision,
                "device": "cpu",
                "load_time_s": round(self.load_times_s.get("embedding", 0.0), 3),
            },
            "reranker": {
                "repo_id": self.reranker_spec.repo_id,
                "revision": self.reranker_spec.revision,
                "device": "cpu",
                "load_time_s": round(self.load_times_s.get("reranker", 0.0), 3),
            },
            "generator": {
                "repo_id": self.generator_spec.repo_id,
                "revision": self.generator_spec.revision,
                "device": self.generator_device or self.device,
                "load_time_s": round(self.load_times_s.get("generator", 0.0), 3),
            },
            "offline_mode": config.offline_mode_enabled(),
            "local_files_only": self.local_files_only,
            "notes": list(self.notes),
        }
