"""The nomic-embed-text-v1.5 engine: one embedding model behind every semantic task.

Backend: sentence-transformers loading the hub checkpoint at a pinned
revision (prompts.HF_MODEL_REVISION) with nomic's remote BERT code. That is
the only backend. The `nomic` SDK / GGUF runtime is deliberately not used:
it layer-norms the raw vector before Matryoshka truncation, while the trained
heads in models/*/master_matryoshka_weights.pt were fit on this path's
truncate-then-normalise embeddings. Mixing the two would feed every head
inputs from a different distribution.

What runs on it, and at which Matryoshka width:

    task                      prefix            dim   caller
    watcher relevance filter  query/document    768   job_service.semantic_filter_items
    resume <-> job fit        query/document    768*  job_match.judge_jobs_neural (--dim)
    seniority head            classification    384   job_level.classify_title_neural
    posting boilerplate head  classification    768   posting_classifier
    skill-term scoring        classification    768   structured._listing_keywords
    skills-to-JD ranking      query/document    128   structured._semantic_skill_scores
    cross-ATS dedup vectors   clustering        128   jba/semantic_dedup.py

Truncating the vector does NOT make the encoder cheaper -- the transformer
always runs at full width; a Matryoshka slice only shrinks what is stored
and dot-producted. So widths are chosen for storage (dedup, skills cache)
or for accuracy (everything thresholded runs at 768), and the per-thread /
per-call swapping below exists so one loaded model serves all of them.
Thresholds are calibrated per width: a score at 384 is not a score at 768.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from services import capacity
from services.semantic.prompts import (
    BOILERPLATE_ANCHOR,
    DEFAULT_EMBEDDING_DIM,
    DUTY_ANCHOR,
    GENERIC_TERM_ANCHOR,
    HF_MODEL_ID,
    HF_MODEL_REVISION,
    MASTER_EMBEDDING_DIM,
    MATRYOSHKA_DIMS,
    PREFIX_CLASSIFY,
    PREFIX_CLUSTER,
    PREFIX_SEARCH_DOC,
    PREFIX_SEARCH_QUERY,
    SENIORITY_ANCHORS,
    SENIORITY_LABELS,
    SKILL_ANCHOR,
    TASK_CLASSIFICATION,
    TASK_CLUSTERING,
    TASK_SEARCH_DOC,
    TASK_SEARCH_QUERY,
)

# Minimum free memory in GB before an encode is attempted.
MIN_MEMORY_GB = 1.0
# Default cap on torch intra-op threads. torch otherwise takes every core,
# and this model shares the host with hundreds of scrape threads; see
# job_service.semantic_inference_threads for the measurement behind it.
DEFAULT_INFERENCE_THREADS_MAX = 4

_TASK_PREFIXES: dict[str, str] = {
    TASK_SEARCH_DOC: PREFIX_SEARCH_DOC,
    TASK_SEARCH_QUERY: PREFIX_SEARCH_QUERY,
    TASK_CLASSIFICATION: PREFIX_CLASSIFY,
    TASK_CLUSTERING: PREFIX_CLUSTER,
}


def task_prefix(task_type: str) -> str:
    """The nomic prefix for a task; an unknown task is a caller bug, not a default."""
    try:
        return _TASK_PREFIXES[task_type]
    except KeyError:
        raise ValueError(f"Unknown nomic task type {task_type!r}; expected one of {sorted(_TASK_PREFIXES)}") from None


def _check_dim(dim: int) -> int:
    if dim not in MATRYOSHKA_DIMS:
        raise ValueError(f"Invalid dimension {dim}. Supported Matryoshka dimensions: {MATRYOSHKA_DIMS}")
    return dim


def _unit(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


class SemanticEngine:
    """One loaded nomic model, sliced per call to whichever Matryoshka width a task needs."""

    _instance: SemanticEngine | None = None
    _lock = threading.Lock()

    # Workload -> width. Scoring workloads are pinned at 768 because their
    # thresholds were calibrated there; storage workloads are narrow.
    DEFAULT_WORKLOAD_DIMENSIONS: dict[str, int] = {
        "dedup": 128,
        "skills": 128,
        "watcher": 768,
        "search": 768,
        "neural_judge": 768,
        "bestjobs": 768,
        "classification": 384,
        "posting": 768,
        "seniority": 384,
        "skill_terms": 768,
        "high_precision": 768,
        "ultra_fast": 64,
    }

    def __init__(self) -> None:
        self._current_dim: int = DEFAULT_EMBEDDING_DIM
        self._active_backend: str = "none"
        self._active_task: str = "seniority"
        self._model: Any | None = None
        self._load_error: str | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._local = threading.local()
        self._threads: int = max(
            1, min(DEFAULT_INFERENCE_THREADS_MAX, int(capacity.cpu_limit()) // 3)
        )

        # Single-text LRU: (text, dim, task_type, normalize) -> vector
        self._embedding_cache: dict[tuple[str, int, str, bool], np.ndarray] = {}
        self._max_cache_entries: int = 4096

        # Anchors are embedded once at 768 and sliced + renormalised per width.
        self._master_anchors: dict[str, tuple[np.ndarray, list[str]]] = {}  # quality: allow QD004 (bounded: one per anchor set)
        self._cached_anchor_slices: dict[tuple[str, int], tuple[np.ndarray, list[str]]] = {}  # quality: allow QD004 (bounded: anchor sets x embedding dims)

        # Trained Matryoshka heads: task -> W in R^{C x 768}, b in R^C, labels
        self._task_weights: dict[str, dict[str, Any]] = {}  # quality: allow QD004 (bounded: one per head task)
        self._sliced_task_weights_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, list[str]]] = {}

        self._load_default_task_weights()

    @classmethod
    def instance(cls) -> SemanticEngine:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # ========================================================================
    # Backend
    # ========================================================================
    def set_inference_threads(self, threads: int) -> None:
        """Bound torch's intra-op pool; applied now if loaded, else at load."""
        self._threads = max(1, int(threads))
        if self._model is not None:
            try:
                import torch

                torch.set_num_threads(self._threads)
            except Exception:
                pass

    def inference_threads(self) -> int:
        return self._threads

    def _load_model(self) -> Any | None:
        """Load the pinned checkpoint once; a failure is remembered, not retried per call.

        Retrying a failed load on every encode made one broken install cost a
        multi-second import attempt per posting.
        """
        if self._model is not None or self._load_error is not None:
            return self._model
        with self._load_lock:
            if self._model is not None or self._load_error is not None:
                return self._model
            try:
                # Before the import: the tokenizers' pool is sized at import time.
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                import torch
                from sentence_transformers import SentenceTransformer

                torch.set_num_threads(self._threads)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = SentenceTransformer(
                    HF_MODEL_ID,
                    revision=HF_MODEL_REVISION,
                    trust_remote_code=True,
                    device=device,
                )
                self._active_backend = "nomic-transformer"
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                print(f"[SemanticEngine] nomic model unavailable: {self._load_error}")
            return self._model

    def available(self) -> bool:
        """True once the model is loaded (loads it on first call)."""
        return self._load_model() is not None

    def unavailable_reason(self) -> str | None:
        return self._load_error

    def _backend_encode(self, prefixed: list[str], batch_size: int) -> np.ndarray | None:
        """Raw 768-d vectors for already-prefixed texts, or None if the model is unavailable."""
        model = self._load_model()
        if model is None:
            return None
        try:
            raw = model.encode(
                prefixed, batch_size=batch_size, normalize_embeddings=False, show_progress_bar=False
            )
        except Exception as exc:
            if "out of memory" not in str(exc).lower():
                raise
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sub = max(8, batch_size // 4)
            raw = np.vstack([
                model.encode(prefixed[i : i + sub], batch_size=sub, normalize_embeddings=False, show_progress_bar=False)
                for i in range(0, len(prefixed), sub)
            ])
        vecs = np.asarray(raw, dtype=np.float32)
        return vecs[np.newaxis, :] if vecs.ndim == 1 else vecs

    def encode(
        self,
        texts: str | Sequence[str],
        dim: int | None = None,
        task_type: str = TASK_SEARCH_DOC,
        normalize: bool = True,
        batch_size: int = 64,
        normalize_embeddings: bool | None = None,
        **kwargs: Any,
    ) -> np.ndarray | None:
        """Prefix by task, encode, slice to `dim`, then L2-normalise.

        Returns (N, dim) for a list and (dim,) for a single string, or None
        when the model cannot run on this host.
        """
        if normalize_embeddings is not None:
            normalize = normalize_embeddings
        target_dim = _check_dim(dim if dim is not None else self.get_dimension())
        prefix = task_prefix(task_type)
        single = isinstance(texts, str)
        text_list: list[str] = [texts] if isinstance(texts, str) else list(texts)
        if not text_list:
            return np.empty((0, target_dim), dtype=np.float32)
        if not capacity.can_afford(MIN_MEMORY_GB):
            return None

        # Check cache for each text
        cached_results: dict[int, np.ndarray] = {}
        misses_indices: dict[str, list[int]] = {}

        with self._cache_lock:
            for idx, text in enumerate(text_list):
                key = (text, target_dim, task_type, normalize)
                hit = self._embedding_cache.get(key)
                if hit is not None:
                    cached_results[idx] = hit.copy()
                else:
                    misses_indices.setdefault(text, []).append(idx)

        # Fast path: if all texts are cached, return immediately
        if len(cached_results) == len(text_list):
            out_vecs = np.empty((len(text_list), target_dim), dtype=np.float32)
            for idx in range(len(text_list)):
                out_vecs[idx] = cached_results[idx]
            return out_vecs[0] if single else out_vecs

        # Encode distinct missed texts
        unique_miss_texts = list(misses_indices.keys())
        with self._inference_lock:
            encoded_misses = self._backend_encode([f"{prefix}{t}" for t in unique_miss_texts], batch_size)
        if encoded_misses is None:
            return None
        encoded_misses = encoded_misses[:, :target_dim]
        if normalize:
            encoded_misses = _unit(encoded_misses)

        # Assemble full output array
        out_vecs = np.empty((len(text_list), target_dim), dtype=np.float32)
        for idx, vec in cached_results.items():
            out_vecs[idx] = vec

        new_cache_entries: list[tuple[tuple[str, int, str, bool], np.ndarray]] = []
        for text, vec in zip(unique_miss_texts, encoded_misses):
            for idx in misses_indices[text]:
                out_vecs[idx] = vec
            new_cache_entries.append(((text, target_dim, task_type, normalize), vec.copy()))
        self._cache_put(new_cache_entries)

        return out_vecs[0] if single else out_vecs

    def _cache_put(self, entries: list[tuple[tuple[str, int, str, bool], np.ndarray]]) -> None:
        with self._cache_lock:
            excess = (len(self._embedding_cache) + len(entries)) - self._max_cache_entries
            if excess > 0:
                evict_count = max(excess, self._max_cache_entries // 4)
                for k in list(self._embedding_cache)[:evict_count]:
                    self._embedding_cache.pop(k, None)
            for key, vec in entries:
                self._embedding_cache[key] = vec

    def encode_with_tokens(
        self,
        texts: Sequence[str],
        dim: int | None = None,
        task_type: str = TASK_CLASSIFICATION,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, list[tuple[list[int], Any]]] | None:
        """Unit pooled vectors AND per-token last hidden states, from one forward pass.

        The pooled vectors are exactly what encode(texts, dim, task_type,
        normalize=True) returns and are stored under the same cache keys, so
        a later encode() of these texts (the boilerplate head's) is a cache
        hit. The token states are (input_ids, (L, 768) float tensor) per text,
        trimmed to that text's own tokens; they are not cached.

        None when the model cannot run on this host.
        """
        target_dim = _check_dim(dim if dim is not None else self.get_dimension())
        text_list = list(texts)
        if not text_list:
            return np.empty((0, target_dim), dtype=np.float32), []
        if not capacity.can_afford(MIN_MEMORY_GB):
            return None
        model = self._load_model()
        if model is None:
            return None
        import torch

        prefixed = [f"{task_prefix(task_type)}{t}" for t in text_list]
        # model.encode(output_value=None) would return both, but it indexes
        # every output feature per sentence and crashes on the string-valued
        # one (sentence-transformers 5.5), so batch through forward() here the
        # way encode() does: longest first, so batches pad little.
        order = sorted(range(len(prefixed)), key=lambda i: -len(prefixed[i]))
        pooled = np.empty((len(prefixed), MASTER_EMBEDDING_DIM), dtype=np.float32)
        tokens: list[tuple[list[int], Any]] = [([], None)] * len(prefixed)
        with self._inference_lock, torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                # sentence-transformers 5.5 renamed tokenize to preprocess and
                # warns on the old name; older installs only have tokenize.
                prepare = getattr(model, "preprocess", None) or model.tokenize
                features = prepare([prefixed[i] for i in idx])
                features = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in features.items()}
                out = model.forward(features)
                sentence = out["sentence_embedding"].float().cpu()
                states = out["token_embeddings"].float().cpu()
                mask = out["attention_mask"].cpu()
                ids = out["input_ids"].cpu()
                for row, i in enumerate(idx):
                    pooled[i] = sentence[row].numpy()
                    n = int(mask[row].sum())
                    tokens[i] = (ids[row, :n].tolist(), states[row, :n].clone())
        vecs = _unit(pooled[:, :target_dim])
        self._cache_put([((t, target_dim, task_type, True), v.copy()) for t, v in zip(text_list, vecs)])
        return vecs, tokens

    def active_backend(self) -> str:
        return self._active_backend

    # ========================================================================
    # Trained Matryoshka heads
    # ========================================================================
    def _load_default_task_weights(self) -> None:
        root = Path(__file__).resolve().parents[3]
        for task, folder in (("seniority", "seniority_encoder"), ("posting", "posting_encoder")):
            path = root / "models" / folder / "master_matryoshka_weights.pt"
            if path.is_file():
                self.load_task_weights(task, path)
        heads_dir = root / "data" / "semantic_heads"
        if heads_dir.is_dir():
            for p in heads_dir.glob("*/master_matryoshka_weights.pt"):
                head_name = p.parent.name
                if head_name not in self._task_weights:
                    self.load_task_weights(head_name, p)

    def load_task_weights(self, task_name: str, path: str | Path) -> bool:
        """Register a head: W in R^{C x 768}, b in R^C, trained on this backend's vectors."""
        pt_path = Path(path)
        if not pt_path.is_file():
            return False
        try:
            import torch

            data = torch.load(pt_path, map_location="cpu", weights_only=False)
            w = data["weight"].float().numpy()
            b = data.get("bias")
            self._task_weights[task_name] = {
                "weight": w,
                "bias": b.float().numpy() if b is not None else np.zeros(w.shape[0], dtype=np.float32),
                "classes": list(data.get("classes", [])),
                "master_dim": int(data.get("master_dim", w.shape[-1])),
            }
            for k in [k for k in self._sliced_task_weights_cache if k[0] == task_name]:
                del self._sliced_task_weights_cache[k]
            return True
        except Exception:
            return False

    def has_task_weights(self, task_name: str) -> bool:
        return task_name in self._task_weights

    def get_registered_tasks(self) -> list[str]:
        return list(self._task_weights)

    def get_task_weights(
        self, task_name: str, dim: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
        """The head's weights sliced to a Matryoshka width."""
        if task_name not in self._task_weights:
            return None
        target_dim = _check_dim(dim if dim is not None else self.get_dimension())
        cached = self._sliced_task_weights_cache.get((task_name, target_dim))
        if cached is None:
            entry = self._task_weights[task_name]
            cached = (entry["weight"][:, :target_dim].copy(), entry["bias"], entry["classes"])
            self._sliced_task_weights_cache[(task_name, target_dim)] = cached
        return cached

    def predict_task(
        self,
        texts: str | list[str],
        task_name: str | None = None,
        dim: int | None = None,
    ) -> list[tuple[str, float]] | tuple[str, float] | None:
        """Softmax over a head at width `dim`; `task_name` defaults to the using_task() one."""
        task_name = task_name or getattr(self._local, "task", self._active_task)
        if not task_name:
            return None  # no head named and none active: get_task_weights finds nothing
        target_dim = dim if dim is not None else self.get_dimension()
        weights = self.get_task_weights(task_name, dim=target_dim)
        if weights is None:
            return None
        w_d, b, classes = weights
        single = isinstance(texts, str)
        text_list: list[str] = [texts] if isinstance(texts, str) else texts
        if not text_list:
            return None if single else []
        vecs = self.encode(text_list, dim=target_dim, task_type=TASK_CLASSIFICATION, normalize=True)
        if vecs is None:
            return None
        if vecs.ndim == 1:
            vecs = vecs[np.newaxis, :]
        logits = vecs @ w_d.T + b
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        results = [(classes[int(np.argmax(row))], float(row.max())) for row in probs]
        return results[0] if single else results

    @contextmanager
    def using_task(self, task_name: str, dim: int | None = None) -> Iterator[SemanticEngine]:
        """Thread-local head (and optionally width) swap for predict_task()."""
        old_task = getattr(self._local, "task", self._active_task)
        old_dim = self.get_dimension()
        self._local.task = task_name
        if dim is not None:
            self.set_dimension(dim)
        try:
            yield self
        finally:
            self._local.task = old_task
            self.set_dimension(old_dim)

    # ========================================================================
    # Matryoshka width selection
    # ========================================================================
    def get_dimension(self) -> int:
        """This thread's width, else the process default."""
        return getattr(self._local, "dim", self._current_dim)

    def set_dimension(self, dim: int) -> None:
        self._local.dim = _check_dim(dim)

    def set_global_default_dimension(self, dim: int) -> None:
        """Process default for callers that name no width (settings: semantic.dimension)."""
        self._current_dim = _check_dim(dim)

    def resolve_dynamic_dimension(
        self,
        workload: str | None = None,
        batch_size: int = 1,
        requested_dim: int | None = None,
        auto_scale: bool = True,
    ) -> int:
        """Pick a width: explicit request > thread override > workload > process default.

        `auto_scale` then narrows it for very large batches or a host short
        on memory. That saves vector storage only (the encoder cost is the
        same at every width), so thresholded scoring must pass
        auto_scale=False: a narrower slice moves the score scale.
        """
        if requested_dim is not None:
            target = _check_dim(requested_dim)
        elif hasattr(self._local, "dim"):
            target = self._local.dim
        elif workload and workload.lower() in self.DEFAULT_WORKLOAD_DIMENSIONS:
            target = self.DEFAULT_WORKLOAD_DIMENSIONS[workload.lower()]
        else:
            target = self._current_dim

        if auto_scale:
            if batch_size >= 256 and target > 128:
                target = 128
            elif batch_size >= 128 and target > 256:
                target = 256
            elif not capacity.can_afford(MIN_MEMORY_GB + 1.0) and target > 128:
                idx = MATRYOSHKA_DIMS.index(target)
                target = MATRYOSHKA_DIMS[min(len(MATRYOSHKA_DIMS) - 1, idx + 1)]
        return target

    def get_active_dimensions(self) -> dict[str, Any]:
        return {
            "current_thread_dim": self.get_dimension(),
            "global_default_dim": self._current_dim,
            "workload_defaults": dict(self.DEFAULT_WORKLOAD_DIMENSIONS),
            "supported_dims": list(MATRYOSHKA_DIMS),
        }

    @contextmanager
    def using_dimension(self, dim: int) -> Iterator[SemanticEngine]:
        """Temporarily swap this thread's width."""
        old_dim = self.get_dimension()
        self.set_dimension(dim)
        try:
            yield self
        finally:
            self.set_dimension(old_dim)

    # ========================================================================
    # Anchors: embedded once at 768, sliced per width
    # ========================================================================
    def _anchors_for_dim(
        self, name: str, texts: Callable[[], tuple[list[str], list[str]]], dim: int
    ) -> tuple[np.ndarray, list[str]] | None:
        cached = self._cached_anchor_slices.get((name, dim))
        if cached is not None:
            return cached
        master = self._master_anchors.get(name)
        if master is None:
            anchor_texts, labels = texts()
            vecs = self.encode(anchor_texts, dim=MASTER_EMBEDDING_DIM, task_type=TASK_CLASSIFICATION, normalize=False)
            if vecs is None:
                return None
            master = self._master_anchors[name] = (vecs, labels)
        sliced = (_unit(master[0][:, :dim]), master[1])
        self._cached_anchor_slices[(name, dim)] = sliced
        return sliced

    def _get_seniority_anchors_for_dim(self, dim: int) -> tuple[np.ndarray, list[str]] | None:
        labels = list(SENIORITY_LABELS)
        return self._anchors_for_dim("seniority", lambda: ([SENIORITY_ANCHORS[l] for l in labels], labels), dim)

    def _get_bp_anchors_for_dim(self, dim: int) -> np.ndarray | None:
        got = self._anchors_for_dim(
            "bp", lambda: ([BOILERPLATE_ANCHOR, DUTY_ANCHOR], ["boilerplate", "duty"]), dim
        )
        return None if got is None else got[0]

    def _get_skill_anchors_for_dim(self, dim: int) -> np.ndarray | None:
        got = self._anchors_for_dim(
            "skill", lambda: ([SKILL_ANCHOR, GENERIC_TERM_ANCHOR], ["skill", "generic"]), dim
        )
        return None if got is None else got[0]

    # ========================================================================
    # Seniority
    # ========================================================================
    def classify_seniority(
        self, title: str, dim: int | None = None, use_head: bool = True
    ) -> tuple[str, float] | None:
        """One of the six tiers for a title: the trained head, else anchor cosine."""
        if not title or not title.strip():
            return None
        target_dim = dim if dim is not None else self.resolve_dynamic_dimension("seniority", auto_scale=False)
        if use_head and "seniority" in self._task_weights:
            pred = self.predict_task(title.strip(), "seniority", dim=target_dim)
            if isinstance(pred, tuple):
                return pred
        anchors = self._get_seniority_anchors_for_dim(target_dim)
        if anchors is None:
            return None
        anchor_vecs, labels = anchors
        title_vec = self.encode(title.strip(), dim=target_dim, task_type=TASK_CLASSIFICATION)
        if title_vec is None:
            return None
        scores = anchor_vecs @ title_vec
        best = int(np.argmax(scores))
        return labels[best], float(scores[best])

    # ========================================================================
    # Posting pieces / boilerplate
    # ========================================================================
    def classify_posting_piece(self, piece: str, dim: int | None = None) -> tuple[str, float] | None:
        """SKILL_DUTY, BOILERPLATE, ROLE_FACTS or COMPANY_CONTEXT, from the posting head."""
        if not piece or not piece.strip() or "posting" not in self._task_weights:
            return None
        target_dim = dim if dim is not None else self.resolve_dynamic_dimension("posting", auto_scale=False)
        pred = self.predict_task(piece.strip(), "posting", dim=target_dim)
        return pred if isinstance(pred, tuple) else None

    def filter_boilerplate(
        self,
        chunks: list[str],
        threshold: float = 0.15,
        dim: int | None = None,
        head_threshold: float = 0.80,
        use_head: bool = True,
    ) -> list[str]:
        """Drop boilerplate chunks: the posting head at `head_threshold`, else the anchor margin.

        0.80 is the head's measured operating point at 768 (see
        posting_classifier's docstring); `threshold` is the anchor fallback's
        (boilerplate - duty) margin.
        """
        if not chunks:
            return []
        target_dim = dim if dim is not None else self.resolve_dynamic_dimension("posting", auto_scale=False)
        if use_head and "posting" in self._task_weights:
            preds = self.predict_task([c.strip() for c in chunks], "posting", dim=target_dim)
            if isinstance(preds, list):
                return [
                    orig for orig, (label, prob) in zip(chunks, preds)
                    if not (label == "BOILERPLATE" and prob >= head_threshold)
                ]
        anchors = self._get_bp_anchors_for_dim(target_dim)
        vecs = self.encode([c.strip() for c in chunks], dim=target_dim, task_type=TASK_CLASSIFICATION)
        if anchors is None or vecs is None:
            return list(chunks)
        margins = vecs @ anchors[0] - vecs @ anchors[1]
        return [orig for orig, m in zip(chunks, margins) if float(m) < threshold]

    # ========================================================================
    # Skill terms
    # ========================================================================
    def score_skill_terms(self, terms: Sequence[str], dim: int | None = None) -> list[float] | None:
        """(skill anchor - generic anchor) cosine margin per candidate term.

        A soft signal, not a tagger: on 100 held-out terms at 768 the margin
        ranks a real skill above a generic posting word 77% of the time, and
        a margin >= 0.02 passes 40% of skills and 4% of generic words.
        """
        terms = [str(t).strip() for t in terms]
        if not terms:
            return []
        target_dim = dim if dim is not None else self.resolve_dynamic_dimension("skill_terms", auto_scale=False)
        anchors = self._get_skill_anchors_for_dim(target_dim)
        vecs = self.encode(terms, dim=target_dim, task_type=TASK_CLASSIFICATION)
        if anchors is None or vecs is None:
            return None
        return [float(m) for m in (vecs @ anchors[0] - vecs @ anchors[1])]

    # ========================================================================
    # Cross-ATS dedup
    # ========================================================================
    def compute_job_embeddings(
        self,
        jobs: list[dict[str, Any]],
        dims: int | None = None,
        text_for: Callable[[dict[str, Any]], str] | None = None,
    ) -> np.ndarray | None:
        """Dedup vectors under nomic's clustering task (its documented de-dup task).

        `text_for` builds each job's text; semantic_dedup passes its
        boilerplate-stripped canonical form so two postings are compared on
        their duties, not on a shared EEO paragraph.
        """
        if not jobs:
            return None
        target_dim = self.resolve_dynamic_dimension(workload="dedup", batch_size=len(jobs), requested_dim=dims)
        if text_for is None:
            def text_for(j: dict[str, Any]) -> str:
                parts = [
                    str(j.get("title") or "").strip(),
                    str(j.get("company") or "").strip(),
                    str(j.get("location") or "").strip(),
                    str(j.get("description") or j.get("snippet") or j.get("summary") or "").strip(),
                ]
                return " | ".join(p for p in parts if p)
        return self.encode([text_for(j) for j in jobs], dim=target_dim, task_type=TASK_CLUSTERING, normalize=True)

    # ========================================================================
    # Resume <-> job fit
    # ========================================================================
    def score_resume_fit(self, resume_text: str, job_text: str, dim: int | None = None) -> float:
        """Cosine of resume (query) against job (document), clipped to [0, 1]; 0.5 when unknown."""
        r_text = str(resume_text or "").strip()
        j_text = str(job_text or "").strip()
        if not r_text or not j_text:
            return 0.5
        target_dim = self.resolve_dynamic_dimension("neural_judge", requested_dim=dim, auto_scale=False)
        r_vec = self.encode(r_text, dim=target_dim, task_type=TASK_SEARCH_QUERY)
        j_vec = self.encode(j_text, dim=target_dim, task_type=TASK_SEARCH_DOC)
        if r_vec is None or j_vec is None:
            return 0.5
        return max(0.0, min(1.0, float(np.dot(r_vec, j_vec))))

    def score_resume_fit_batch(self, resume_text: str, job_texts: list[str], dim: int | None = None) -> list[float]:
        """score_resume_fit for many jobs with one resume encode."""
        if not job_texts:
            return []
        cleaned_jobs = [str(j or "").strip() or "Job Position" for j in job_texts]
        r_text = str(resume_text or "").strip()
        if not r_text:
            return [0.5] * len(cleaned_jobs)
        target_dim = self.resolve_dynamic_dimension("neural_judge", requested_dim=dim, auto_scale=False)
        r_vec = self.encode(r_text, dim=target_dim, task_type=TASK_SEARCH_QUERY, normalize=True)
        if r_vec is None:
            return [0.5] * len(cleaned_jobs)
        j_vecs = self.encode(
            cleaned_jobs, dim=target_dim, task_type=TASK_SEARCH_DOC, normalize=True
        )
        if j_vecs is None:
            return [0.5] * len(cleaned_jobs)
        return [max(0.0, min(1.0, float(s))) for s in j_vecs @ r_vec]


def get_semantic_engine() -> SemanticEngine:
    return SemanticEngine.instance()
