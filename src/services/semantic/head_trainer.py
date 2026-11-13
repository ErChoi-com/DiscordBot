"""Continuous and iterative training manager for Nomic Matryoshka classification heads.

Enables:
1. Dynamic creation of classification and projection heads.
2. Ergonomic ingestion and validation of labeled datasets with deduplication and auto-splitting.
3. Persistent 768-d embedding caching so iterative fine-tuning completes in seconds.
4. Continuous / warm-start training across all Matryoshka dimensions (768, 512, 384, 256, 128, 64).
5. Comprehensive multi-dimensional evaluation (accuracy, macro F1, per-class metrics).
6. Zero-downtime hot reloading directly into the active SemanticEngine singleton.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except (ImportError, ModuleNotFoundError):
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = None  # type: ignore
    TensorDataset = None  # type: ignore
    HAS_TORCH = False

from services.semantic.engine import SemanticEngine, get_semantic_engine
from services.semantic.prompts import (
    DEFAULT_EMBEDDING_DIM,
    MASTER_EMBEDDING_DIM,
    MATRYOSHKA_DIMS,
    TASK_CLASSIFICATION,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HEADS_DIR = ROOT / "data" / "semantic_heads"
MODELS_DIR = ROOT / "models"


def _text_hash(text: str) -> str:
    """Stable 16-char hex hash of normalized text."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


if TYPE_CHECKING:
    _BaseHead = nn.Module
else:
    _BaseHead = nn.Module if (HAS_TORCH and nn is not None) else object


class MatryoshkaLinearHead(_BaseHead):
    """Linear classifier head jointly sliced across Matryoshka dimensions."""

    weight: Any  # a Parameter, or None where torch is missing
    bias: Any

    def __init__(self, master_dim: int, num_classes: int) -> None:
        if HAS_TORCH and nn is not None:
            super().__init__()
            self.master_dim = master_dim
            self.num_classes = num_classes
            self.weight = nn.Parameter(torch.empty(num_classes, master_dim))
            self.bias = nn.Parameter(torch.zeros(num_classes))
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        else:
            self.master_dim = master_dim
            self.num_classes = num_classes
            self.weight = None
            self.bias = None

    def forward_dim(self, x: Any, dim: int) -> Any:
        """Forward pass for dimension d with unit L2 normalization."""
        if not HAS_TORCH or nn is None:
            raise RuntimeError("PyTorch is required for forward pass.")
        x_d = x[:, :dim]
        x_d = nn.functional.normalize(x_d, p=2, dim=-1)
        w_d = self.weight[:, :dim]
        return torch.matmul(x_d, w_d.t()) + self.bias


class SemanticHeadManager:
    """Manages head lifecycle, data ingestion, iterative training, and inference."""

    _instance: SemanticHeadManager | None = None

    def __init__(self, heads_dir: Path | None = None) -> None:
        self.heads_dir = Path(heads_dir) if heads_dir else DEFAULT_HEADS_DIR
        self.heads_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = MODELS_DIR

    @classmethod
    def instance(cls) -> SemanticHeadManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------------
    # Head Discovery & Resolution
    # ------------------------------------------------------------------------

    def _resolve_head_path(self, head_name: str) -> tuple[Path, bool]:
        """Returns (head_dir, is_builtin)."""
        clean = head_name.strip().lower()

        # Check builtin model locations
        builtin_map = {
            "posting": self.models_dir / "posting_encoder",
            "posting_encoder": self.models_dir / "posting_encoder",
            "seniority": self.models_dir / "seniority_encoder",
            "seniority_encoder": self.models_dir / "seniority_encoder",
        }
        if clean in builtin_map and builtin_map[clean].is_dir():
            return builtin_map[clean], True

        # Check existing in models_dir
        if (self.models_dir / clean).is_dir():
            return self.models_dir / clean, True

        # Default to data/semantic_heads/<clean>
        custom_dir = self.heads_dir / clean
        return custom_dir, False

    def list_heads(self, include_metrics: bool = True) -> list[dict[str, Any]]:
        """List all available classification heads, sample counts, and performance metrics."""
        heads: list[dict[str, Any]] = []

        # 1. Builtin heads
        for name, folder in [("posting", "posting_encoder"), ("seniority", "seniority_encoder")]:
            p = self.models_dir / folder
            if not p.is_dir():
                continue
            meta_file = p / "matryoshka_meta.json"
            if not meta_file.is_file():
                meta_file = p / "meta.json"

            meta: dict[str, Any] = {}
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

            weights_file = p / "master_matryoshka_weights.pt"
            classes = meta.get("labels") or meta.get("classes") or []

            m_768 = meta.get("metrics_by_dimension", {}).get("768") or meta.get("full_768d_metrics") or {}
            m_384 = meta.get("metrics_by_dimension", {}).get("384") or meta.get("production_384d_metrics") or {}

            heads.append({
                "head_name": name,
                "is_builtin": True,
                "path": str(p),
                "has_weights": weights_file.is_file(),
                "num_classes": len(classes),
                "classes": classes,
                "trained_samples": meta.get("trained_samples", 0),
                "val_samples": meta.get("val_samples", 0),
                "acc_768": round(float(m_768.get("accuracy", 0.0)), 4) if m_768 else None,
                "macro_f1_768": round(float(m_768.get("macro_f1", 0.0)), 4) if m_768 else None,
                "acc_384": round(float(m_384.get("accuracy", 0.0)), 4) if m_384 else None,
                "macro_f1_384": round(float(m_384.get("macro_f1", 0.0)), 4) if m_384 else None,
            })

        # 2. Custom heads in data/semantic_heads/
        if self.heads_dir.is_dir():
            for d in sorted(self.heads_dir.iterdir()):
                if not d.is_dir() or d.name.startswith("."):
                    continue
                name = d.name
                meta_file = d / "head_meta.json"
                meta = {}
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                weights_file = d / "master_matryoshka_weights.pt"
                dataset_file = d / "dataset.jsonl"
                classes = meta.get("classes") or meta.get("labels") or []

                m_768 = meta.get("metrics_by_dimension", {}).get("768") or {}
                m_384 = meta.get("metrics_by_dimension", {}).get("384") or {}

                heads.append({
                    "head_name": name,
                    "is_builtin": False,
                    "path": str(d),
                    "has_weights": weights_file.is_file(),
                    "has_dataset": dataset_file.is_file(),
                    "num_classes": len(classes),
                    "classes": classes,
                    "trained_samples": meta.get("train_samples", meta.get("trained_samples", 0)),
                    "val_samples": meta.get("val_samples", 0),
                    "acc_768": round(float(m_768.get("accuracy", 0.0)), 4) if m_768 else None,
                    "macro_f1_768": round(float(m_768.get("macro_f1", 0.0)), 4) if m_768 else None,
                    "acc_384": round(float(m_384.get("accuracy", 0.0)), 4) if m_384 else None,
                    "macro_f1_384": round(float(m_384.get("macro_f1", 0.0)), 4) if m_384 else None,
                })

        return heads

    def get_head_details(self, head_name: str) -> dict[str, Any]:
        """Fetch complete metadata, dataset stats, and evaluation metrics for a specific head."""
        head_dir, is_builtin = self._resolve_head_path(head_name)
        if not head_dir.is_dir():
            return {"error": f"Head '{head_name}' not found."}

        meta_file = head_dir / "head_meta.json"
        if not meta_file.is_file():
            meta_file = head_dir / "matryoshka_meta.json"
        if not meta_file.is_file():
            meta_file = head_dir / "meta.json"

        meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception as exc:
                meta = {"read_error": str(exc)}

        weights_file = head_dir / "master_matryoshka_weights.pt"
        dataset_file = head_dir / "dataset.jsonl"
        cache_file = head_dir / "nomic_embeddings_cache_768.pt"

        dataset_stats: dict[str, Any] = {"total_items": 0, "by_label": {}, "by_split": {}}
        if dataset_file.is_file():
            try:
                with dataset_file.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        lbl = row.get("label", "unknown")
                        sp = row.get("split", "train")
                        dataset_stats["total_items"] += 1
                        dataset_stats["by_label"][lbl] = dataset_stats["by_label"].get(lbl, 0) + 1
                        dataset_stats["by_split"][sp] = dataset_stats["by_split"].get(sp, 0) + 1
            except Exception:
                pass

        return {
            "head_name": head_name,
            "directory": str(head_dir),
            "is_builtin": is_builtin,
            "has_weights": weights_file.is_file(),
            "has_embeddings_cache": cache_file.is_file(),
            "metadata": meta,
            "dataset_stats": dataset_stats,
        }

    # ------------------------------------------------------------------------
    # Data Ingestion
    # ------------------------------------------------------------------------

    def ingest_data(
        self,
        head_name: str,
        examples: list[dict[str, Any]] | list[tuple[str, str]] | dict[str, str],
        classes: list[str] | None = None,
        task_type: str = TASK_CLASSIFICATION,
        split_ratio: float = 0.2,
        auto_embed: bool = False,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Ingests labeled examples into a head's dataset, creating the head if needed."""
        clean_name = head_name.strip().lower()
        head_dir, is_builtin = self._resolve_head_path(clean_name)
        head_dir.mkdir(parents=True, exist_ok=True)

        meta_file = head_dir / "head_meta.json"
        existing_meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Parse examples into normalized list of {"text": ..., "label": ...}
        normalized_inputs: list[dict[str, str]] = []
        if isinstance(examples, dict):
            for t, l in examples.items():
                normalized_inputs.append({"text": str(t), "label": str(l)})
        elif isinstance(examples, (list, tuple)):
            for item in examples:
                if isinstance(item, dict):
                    t = item.get("text") or item.get("input") or item.get("title") or ""
                    l = item.get("label") or item.get("target") or item.get("class") or ""
                    s = item.get("split")
                    d = {"text": str(t).strip(), "label": str(l).strip()}
                    if s in ("train", "val", "test"):
                        d["split"] = s
                    normalized_inputs.append(d)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    normalized_inputs.append({"text": str(item[0]).strip(), "label": str(item[1]).strip()})

        # Load existing dataset to deduplicate
        dataset_file = head_dir / "dataset.jsonl"
        existing_samples: dict[str, dict[str, Any]] = {}
        if dataset_file.is_file():
            with dataset_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        txt = row.get("text", "").strip()
                        if txt:
                            existing_samples[txt] = row
                    except Exception:
                        pass

        # Determine class list
        configured_classes: list[str] = list(existing_meta.get("classes") or existing_meta.get("labels") or [])
        if classes:
            for c in classes:
                sc = str(c).strip()
                if sc and sc not in configured_classes:
                    configured_classes.append(sc)

        # Process new items
        added = 0
        updated = 0
        duplicates = 0

        for item in normalized_inputs:
            txt = item["text"]
            lbl = item["label"]
            if not txt or len(txt) < 2 or not lbl:
                continue

            if lbl not in configured_classes:
                configured_classes.append(lbl)

            if txt in existing_samples:
                if existing_samples[txt].get("label") != lbl:
                    existing_samples[txt]["label"] = lbl
                    existing_samples[txt]["updated_at"] = datetime.now(timezone.utc).isoformat()
                    updated += 1
                else:
                    duplicates += 1
                continue

            # Assign split
            split = item.get("split")
            if not split:
                # From the text, not from an RNG seeded per call: that gave the
                # k-th item of every call the same draw, so one-at-a-time
                # ingestion (0.639 > 0.2 for the first draw) never made a val row.
                split = "val" if int(_text_hash(txt), 16) / 16**16 < split_ratio else "train"

            existing_samples[txt] = {
                "text": txt,
                "label": lbl,
                "split": split,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            added += 1

        # Write updated dataset.jsonl through a temp file: rewriting it in place
        # and dying part way would leave a truncated labelled dataset.
        tmp_file = dataset_file.with_name(dataset_file.name + ".tmp")
        with tmp_file.open("w", encoding="utf-8") as f:
            for row in existing_samples.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_file.replace(dataset_file)

        # Class counts & split counts
        class_counts = Counter(r["label"] for r in existing_samples.values())
        split_counts = Counter(r.get("split", "train") for r in existing_samples.values())

        # Update metadata
        existing_meta.update({
            "head_name": clean_name,
            "task_type": task_type,
            "classes": configured_classes,
            "description": description or existing_meta.get("description", f"Classifier head for {clean_name}"),
            "master_dim": MASTER_EMBEDDING_DIM,
            "supported_dims": list(MATRYOSHKA_DIMS),
            "total_samples": len(existing_samples),
            "train_samples": split_counts.get("train", 0),
            "val_samples": split_counts.get("val", 0),
            "class_distribution": dict(class_counts),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        if "created_at" not in existing_meta:
            existing_meta["created_at"] = datetime.now(timezone.utc).isoformat()

        meta_file.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")

        # Auto embed if requested
        embedded_count = 0
        if auto_embed and added > 0:
            engine = get_semantic_engine()
            if engine.available():
                input_texts = {item["text"] for item in normalized_inputs}
                uncached = [t for t in existing_samples if t in input_texts]
                self._update_embeddings_cache(head_dir, uncached, engine, task_type=task_type)
                embedded_count = len(uncached)

        return {
            "status": "success",
            "head_name": clean_name,
            "added_samples": added,
            "updated_samples": updated,
            "duplicate_samples": duplicates,
            "total_samples": len(existing_samples),
            "train_samples": split_counts.get("train", 0),
            "val_samples": split_counts.get("val", 0),
            "classes": configured_classes,
            "class_distribution": dict(class_counts),
            "auto_embedded": embedded_count,
        }

    # ------------------------------------------------------------------------
    # Embedding Cache Management
    # ------------------------------------------------------------------------

    def _load_cache(self, head_dir: Path) -> dict[str, torch.Tensor]:
        cache_path = head_dir / "nomic_embeddings_cache_768.pt"
        if cache_path.is_file():
            try:
                data = torch.load(cache_path, map_location="cpu", weights_only=False)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save_cache(self, head_dir: Path, cache: dict[str, torch.Tensor]) -> None:
        cache_path = head_dir / "nomic_embeddings_cache_768.pt"
        tmp_path = cache_path.with_suffix(".tmp")
        try:
            torch.save(cache, tmp_path)
            if tmp_path.exists():
                tmp_path.replace(cache_path)
        except Exception:
            pass

    def _update_embeddings_cache(
        self,
        head_dir: Path,
        texts: list[str],
        engine: SemanticEngine,
        task_type: str = TASK_CLASSIFICATION,
        batch_size: int = 64,
    ) -> dict[str, torch.Tensor]:
        cache = self._load_cache(head_dir)
        missing = [t for t in texts if t not in cache]
        if not missing:
            return cache

        # Encode missing texts in batches at full 768-d un-normalized
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            vecs = engine.encode(chunk, dim=MASTER_EMBEDDING_DIM, task_type=task_type, normalize=False)
            if vecs is not None:
                for t, v in zip(chunk, vecs):
                    cache[t] = torch.tensor(v, dtype=torch.float32)

        self._save_cache(head_dir, cache)
        return cache

    # ------------------------------------------------------------------------
    # Iterative / Continuous Training
    # ------------------------------------------------------------------------

    def train_head(
        self,
        head_name: str,
        epochs: int = 20,
        lr: float = 2e-3,
        batch_size: int = 32,
        weight_decay: float = 1e-4,
        warm_start: bool = True,
        asym_penalty: float = 1.0,
        embed_batch_size: int = 64,
        focal_gamma: float = 0.0,
        protect_labels: tuple[str, ...] = (),
        drop_labels: tuple[str, ...] = (),
        warmup_frac: float = 0.0,
        input_dropout: float = 0.0,
        grad_clip: float = 0.0,
        select_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> dict[str, Any]:
        """Trains or fine-tunes a Matryoshka classifier head across all 6 dimensions.

        The defaults are plain class-weighted cross-entropy. The posting head
        uses the extras its earlier encoder runs used (scripts/posting_train.py):
        focal_gamma down-weights pieces the head already gets right, so the
        noisy middle drives the gradient; asym_penalty multiplies the loss of a
        protect_labels piece predicted as one of drop_labels, because dropping
        a real duty costs a resume more than keeping a stray EEO line;
        warmup_frac ramps the learning rate up over that share of steps before
        the cosine decay; input_dropout drops embedding coordinates in training;
        grad_clip caps the gradient norm per step. select_dim is the dimension
        whose val macro F1 picks the saved epoch, so it should be the one the
        caller runs the head at.
        """
        t0 = time.time()
        head_dir, is_builtin = self._resolve_head_path(head_name)
        if not head_dir.is_dir():
            return {"error": f"Head '{head_name}' directory does not exist. Call ingest_data first."}

        meta_file = head_dir / "head_meta.json"
        if not meta_file.is_file() and (head_dir / "matryoshka_meta.json").is_file():
            meta_file = head_dir / "matryoshka_meta.json"

        meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        classes: list[str] = list(meta.get("classes") or meta.get("labels") or [])
        task_type = meta.get("task_type", TASK_CLASSIFICATION)

        # Load dataset
        dataset_file = head_dir / "dataset.jsonl"
        if not dataset_file.is_file():
            # For builtin heads without dataset.jsonl, check legacy locations
            if head_name == "seniority":
                legacy_file = ROOT / ".resume_lab" / "seniority" / "titles.jsonl"
            elif head_name == "posting":
                legacy_file = ROOT / ".resume_lab" / "boilerplate" / "train_split.jsonl"
            else:
                legacy_file = None

            if legacy_file and legacy_file.is_file():
                dataset_file = legacy_file
            else:
                return {"error": f"No dataset.jsonl found for head '{head_name}'. Ingest data before training."}

        train_samples: list[tuple[str, str]] = []
        val_samples: list[tuple[str, str]] = []

        with dataset_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    txt = row.get("text", "").strip()
                    lbl = row.get("label", "").strip()
                    sp = row.get("split", "train")
                    if txt and lbl:
                        if lbl not in classes:
                            classes.append(lbl)
                        if sp == "val":
                            val_samples.append((txt, lbl))
                        elif sp == "test":
                            # Held out for scripts that score heads against
                            # each other; neither fit nor epoch selection.
                            continue
                        else:
                            train_samples.append((txt, lbl))
                except Exception:
                    continue

        if not train_samples:
            return {"error": f"Head '{head_name}' has 0 training samples in dataset."}

        # If no validation set was marked, hold out 20%
        if not val_samples and len(train_samples) >= 5:
            rng = random.Random(42)
            shuffled = list(train_samples)
            rng.shuffle(shuffled)
            val_size = max(1, int(len(shuffled) * 0.2))
            val_samples = shuffled[:val_size]
            train_samples = shuffled[val_size:]
        elif not val_samples:
            val_samples = list(train_samples)

        label2id = {c: i for i, c in enumerate(classes)}
        id2label = {i: c for i, c in enumerate(classes)}

        # Load / precompute embeddings
        engine = get_semantic_engine()
        all_texts = list({t for t, _ in train_samples + val_samples})
        cache = self._update_embeddings_cache(head_dir, all_texts, engine, task_type=task_type, batch_size=embed_batch_size)

        train_x_list = [cache[t] for t, _ in train_samples if t in cache]
        train_y_list = [label2id[lbl] for t, lbl in train_samples if t in cache]
        val_x_list = [cache[t] for t, _ in val_samples if t in cache]
        val_y_list = [label2id[lbl] for t, lbl in val_samples if t in cache]

        if not train_x_list:
            return {"error": "Failed to compute embeddings for training samples. Check model availability."}

        train_x = torch.stack(train_x_list)
        train_y = torch.tensor(train_y_list, dtype=torch.long)
        val_x = torch.stack(val_x_list)
        val_y = torch.tensor(val_y_list, dtype=torch.long)

        # Inverse frequency class weighting
        train_counts = Counter(train_y_list)
        total_train = len(train_y_list)
        weights = [
            total_train / (len(classes) * max(1, train_counts.get(i, 1)))
            for i in range(len(classes))
        ]
        class_weights_t = torch.tensor(weights, dtype=torch.float32)

        # Model initialization: warm-start or cold-start
        model = MatryoshkaLinearHead(master_dim=MASTER_EMBEDDING_DIM, num_classes=len(classes))
        weights_path = head_dir / "master_matryoshka_weights.pt"
        warm_started = False

        if warm_start and weights_path.is_file():
            try:
                prev_data = torch.load(weights_path, map_location="cpu", weights_only=False)
                prev_w = prev_data.get("weight")
                prev_b = prev_data.get("bias")
                prev_classes = list(prev_data.get("classes", []))
                if prev_w is not None and prev_classes:
                    with torch.no_grad():
                        for c, new_idx in label2id.items():
                            if c in prev_classes:
                                old_idx = prev_classes.index(c)
                                model.weight.data[new_idx] = prev_w[old_idx].float()
                                if prev_b is not None:
                                    model.bias.data[new_idx] = prev_b[old_idx].float()
                    warm_started = True
            except Exception:
                pass

        # Dataloader
        train_dataset = TensorDataset(train_x, train_y)
        train_loader = DataLoader(
            train_dataset,
            batch_size=min(batch_size, len(train_dataset)),
            shuffle=True,
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        step_schedule = warmup_frac > 0
        if step_schedule:
            total_steps = max(1, epochs * len(train_loader))
            warm_steps = max(1, int(total_steps * warmup_frac))

            def _lr_factor(step: int) -> float:
                if step < warm_steps:
                    return (step + 1) / warm_steps
                return 0.5 * (1 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))

            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        protect_ids = torch.tensor([label2id[c] for c in protect_labels if c in label2id], dtype=torch.long)
        drop_ids = torch.tensor([label2id[c] for c in drop_labels if c in label2id], dtype=torch.long)
        penalise = asym_penalty != 1.0 and len(protect_ids) > 0 and len(drop_ids) > 0

        # Training loop across all Matryoshka dimensions
        best_val_f1 = -1.0
        best_results: dict[int, dict[str, Any]] = {}
        # The weights saved are the epoch the metrics describe. Saving the last
        # epoch while reporting the best one shipped a head whose reported F1
        # nobody had measured.
        best_state: tuple[Any, Any] | None = None
        best_epoch = 0
        loss_history: list[float] = []

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            batches = 0

            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                total_loss = torch.tensor(0.0)
                if input_dropout > 0:
                    batch_x = nn.functional.dropout(batch_x, p=input_dropout, training=True)
                protected = torch.isin(batch_y, protect_ids) if penalise else None

                for dim in MATRYOSHKA_DIMS:
                    logits_d = model.forward_dim(batch_x, dim)
                    if not focal_gamma and not penalise:
                        ce = nn.functional.cross_entropy(logits_d, batch_y, weight=class_weights_t)
                    else:
                        ce = nn.functional.cross_entropy(logits_d, batch_y, weight=class_weights_t, reduction="none")
                        if focal_gamma:
                            pt = torch.softmax(logits_d, dim=-1).gather(1, batch_y.unsqueeze(1)).squeeze(1)
                            ce = (1.0 - pt.clamp(1e-6, 1.0)) ** focal_gamma * ce
                        if protected is not None:
                            dropped = torch.isin(logits_d.argmax(dim=-1), drop_ids)
                            ce = torch.where(protected & dropped, ce * asym_penalty, ce)
                        ce = ce.mean()
                    total_loss = total_loss + ce

                total_loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if step_schedule:
                    scheduler.step()

                epoch_loss += float(total_loss.item())
                batches += 1

            if not step_schedule:
                scheduler.step()
            avg_loss = epoch_loss / max(1, batches)
            loss_history.append(round(avg_loss, 4))

            # Evaluate on val set
            model.eval()
            with torch.no_grad():
                results_by_dim = self._eval_matryoshka(model, val_x, val_y, classes)

            prod_f1 = results_by_dim.get(select_dim, {}).get("macro_f1", 0.0)
            if prod_f1 > best_val_f1:
                best_val_f1 = prod_f1
                best_results = results_by_dim
                best_state = (model.weight.detach().cpu().clone(), model.bias.detach().cpu().clone())
                best_epoch = epoch

        best_weight, best_bias = best_state if best_state is not None else (
            model.weight.detach().cpu(), model.bias.detach().cpu(),
        )
        weights_data = {
            "weight": best_weight,
            "bias": best_bias,
            "classes": classes,
            "matryoshka_dims": list(MATRYOSHKA_DIMS),
            "master_dim": MASTER_EMBEDDING_DIM,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "warm_started": warm_started,
        }
        torch.save(weights_data, weights_path)

        # Save evaluation metadata
        meta_data = {
            "head_name": head_name,
            "labels": classes,
            "classes": classes,
            "task_type": task_type,
            "master_dim": MASTER_EMBEDDING_DIM,
            "default_dim": DEFAULT_EMBEDDING_DIM,
            "supported_dims": list(MATRYOSHKA_DIMS),
            "num_classes": len(classes),
            "train_samples": len(train_x_list),
            "val_samples": len(val_x_list),
            "warm_started": warm_started,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "loss": {
                "focal_gamma": focal_gamma,
                "asym_penalty": asym_penalty if penalise else 1.0,
                "protect_labels": list(protect_labels),
                "drop_labels": list(drop_labels),
                "warmup_frac": warmup_frac,
                "input_dropout": input_dropout,
                "grad_clip": grad_clip,
                "select_dim": select_dim,
                "lr": lr,
                "weight_decay": weight_decay,
            },
            "final_loss": round(loss_history[-1], 4) if loss_history else None,
            "metrics_by_dimension": {str(k): v for k, v in best_results.items()},
            "production_384d_metrics": best_results.get(384, {}),
            "full_768d_metrics": best_results.get(768, {}),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_file.write_text(json.dumps(meta_data, indent=2, ensure_ascii=False), encoding="utf-8")

        # Hot-reload into active SemanticEngine
        reloaded = engine.load_task_weights(head_name, weights_path)

        elapsed = round(time.time() - t0, 2)
        return {
            "status": "success",
            "head_name": head_name,
            "training_time_seconds": elapsed,
            "warm_started": warm_started,
            "epochs": epochs,
            "final_loss": loss_history[-1] if loss_history else None,
            "train_samples": len(train_x_list),
            "val_samples": len(val_x_list),
            "classes": classes,
            "hot_reloaded": reloaded,
            "metrics_384": best_results.get(384, {}),
            "metrics_768": best_results.get(768, {}),
            "metrics_128": best_results.get(128, {}),
        }

    def _eval_matryoshka(
        self,
        model: MatryoshkaLinearHead,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
        classes: list[str],
    ) -> dict[int, dict[str, Any]]:
        results: dict[int, dict[str, Any]] = {}
        y_true = val_y.cpu().numpy()

        for dim in MATRYOSHKA_DIMS:
            logits = model.forward_dim(val_x, dim)
            y_pred = logits.argmax(dim=-1).cpu().numpy()

            acc = float(np.mean(y_pred == y_true)) if len(y_true) > 0 else 0.0

            # Per-class precision, recall, F1
            f1s: list[float] = []
            per_class: dict[str, dict[str, Any]] = {}

            for idx, cls_name in enumerate(classes):
                tp = int(np.sum((y_pred == idx) & (y_true == idx)))
                fp = int(np.sum((y_pred == idx) & (y_true != idx)))
                fn = int(np.sum((y_pred != idx) & (y_true == idx)))
                support = int(np.sum(y_true == idx))

                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                f1 = 2 * (prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
                f1s.append(f1)

                per_class[cls_name] = {
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "support": support,
                }

            macro_f1 = float(np.mean(f1s)) if f1s else 0.0
            results[dim] = {
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "per_class": per_class,
            }

        return results

    # ------------------------------------------------------------------------
    # Zero-Overhead Inference
    # ------------------------------------------------------------------------

    def predict(
        self,
        head_name: str,
        texts: str | Sequence[str],
        dim: int | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Runs neural prediction using the trained head and returns probabilities."""
        engine = get_semantic_engine()
        single = isinstance(texts, str)
        text_list: list[str] = [texts] if isinstance(texts, str) else list(texts)

        # Check if head is registered in engine; if not, attempt to load it
        if not engine.has_task_weights(head_name):
            head_dir, _ = self._resolve_head_path(head_name)
            weights_path = head_dir / "master_matryoshka_weights.pt"
            if weights_path.is_file():
                engine.load_task_weights(head_name, weights_path)

        if not engine.has_task_weights(head_name):
            return {"error": f"No trained weights found for head '{head_name}'."}

        target_dim = dim if dim is not None else DEFAULT_EMBEDDING_DIM
        weights = engine.get_task_weights(head_name, dim=target_dim)
        if weights is None:
            return {"error": f"Unable to resolve weights for head '{head_name}' at dimension {target_dim}."}

        w_d, b, classes = weights
        vecs = engine.encode(text_list, dim=target_dim, task_type=TASK_CLASSIFICATION, normalize=True)
        if vecs is None:
            return {"error": "SemanticEngine encoder is currently unavailable."}

        if vecs.ndim == 1:
            vecs = vecs[np.newaxis, :]

        logits = vecs @ w_d.T + b
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)

        outputs: list[dict[str, Any]] = []
        for txt, p_row in zip(text_list, probs):
            best_idx = int(np.argmax(p_row))
            prob_dict = {classes[i]: round(float(p_row[i]), 4) for i in range(len(classes))}
            outputs.append({
                "head_name": head_name,
                "text": txt,
                "dimension": target_dim,
                "prediction": classes[best_idx],
                "confidence": round(float(p_row[best_idx]), 4),
                "probabilities": prob_dict,
            })

        return outputs[0] if single else outputs


def get_head_manager() -> SemanticHeadManager:
    return SemanticHeadManager.instance()
