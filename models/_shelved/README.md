# Shelved models

Nothing in the bot loads these. They were moved here on 2026-11-09 so that the
engine, `list_semantic_heads` and code searches stop finding them. The live
models are the nomic-embed-text-v1.5 heads in `models/posting_encoder/` and
`models/seniority_encoder/`; see `docs/semantic-models.md`.

| Item | What it is | Why it is shelved |
|---|---|---|
| `sentence-transformers_all-MiniLM-L6-v2/` | MiniLM base model (gitignored) | Only the legacy dedup encoder used it, and only under `SEMANTIC_LEGACY_MINILM=1` |
| `posting_encoder_minilm/` | Fine-tuned MiniLM piece + term heads (`posting_encoder.pt`, gitignored), with its meta, tokenizer and eval report | Replaced by the nomic posting head; loads only under `SEMANTIC_LEGACY_MINILM=1` |
| `seniority_encoder_bge/` | Fine-tuned bge-small seniority classifier (`seniority_encoder.pt`, gitignored), with its BERT config and tokenizer | Never read; the nomic seniority head replaced it |
| `semantic_heads/work_mode/` | Custom head, 8 samples, F1 0.22 | No caller |
| `semantic_heads/semantic_filter/` | Head trained on the watcher benchmark (untracked) | No caller |
| `semantic_heads/posting/`, `semantic_heads/seniority/` | `dataset.jsonl` copies byte-identical to the ones in `models/{posting,seniority}_encoder/` | Showed up as phantom "no weights" heads |

Who still points here:
- `services.semantic.legacy.SHELF_DIR`, used by `jba.semantic_dedup` and
  `posting_classifier._legacy_minilm_dir()` (the legacy MiniLM path).
- `scripts/posting_train.py` (MiniLM base and eval-only fallback),
  `scripts/train_seniority_classifier.py` and `scripts/train_dual_seniority.py`
  (they write here, so their `meta.json` can't replace the live seniority
  head's).

To restore a custom head, move its folder back to `data/semantic_heads/`; the
engine registers every `data/semantic_heads/*/master_matryoshka_weights.pt` at
startup. To restore an encoder, move its files back next to the live head and
revert the matching path in the code above.
