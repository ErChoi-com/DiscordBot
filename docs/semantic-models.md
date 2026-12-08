# Semantic models

One embedding model serves every semantic path: **nomic-embed-text-v1.5**,
loaded through `sentence-transformers` from Hugging Face at a pinned commit.
Everything goes through `services.semantic.engine.SemanticEngine`
(`get_semantic_engine()`).

MiniLM is **legacy**. Its artifacts (the posting classifier's
`posting_encoder.pt` and the dedup encoder) load only when
`SEMANTIC_LEGACY_MINILM=1` is set (`services.semantic.legacy`). Without the
flag, a host that can't run nomic loses the semantic paths. It does not fall
back to a second model on a different score scale.

Retired models and heads live in `models/_shelved/` (`SHELF_DIR`), outside
the paths the engine and the head listing scan. Its `README.md` lists each
item and how to restore it.

## The model

| | |
|---|---|
| Checkpoint | `nomic-ai/nomic-embed-text-v1.5` |
| Revision | `e9b6763023c676ca8431644204f50c2b100d9aab` (`prompts.HF_MODEL_REVISION`). This was the HF head as of 2026-09-22. |
| Loader | `SentenceTransformer(..., revision=..., trust_remote_code=True)`. The nomic-bert remote code needs `einops`. |
| Native width | 768, with Matryoshka widths of 512, 384, 256, 128 and 64 |
| Install | `python -m pip install -r requirements-semantic.txt`, into the interpreter the bot runs under |

**Why not the `nomic` SDK / GGUF?** Its local runtime layer-norms before
Matryoshka truncation. The trained heads and the calibrated thresholds were
fit on sentence-transformers vectors (truncate, then L2-normalise), so SDK
vectors come from a different distribution. The SDK is no longer a dependency.

**Why not nomic-embed-text-v2-moe?** It is the only newer nomic text model.
It is multilingual MoE with a 512-token context (v1.5 has 8,192). It would
mean retraining both heads and recalibrating every threshold, for no gain on
English postings.

**Interpreter.** The bot needs torch and sentence-transformers, which are
installed on Python 3.14 here. `run.bat` launches `py -3`. Under a Python
without them, `job_service.semantic_plugin_available()` prints the missing
modules and the interpreter at startup, and matching falls back to keywords.

## Task prefixes

nomic is trained with a task prefix, and every encode adds one
(`engine.task_prefix`):

| Task | Prefix | Used for |
|---|---|---|
| `search_query` | `search_query: ` | watcher query, resume in resume-to-job fit |
| `search_document` | `search_document: ` | postings being searched or scored |
| `classification` | `classification: ` | trained heads, seniority/boilerplate/skill anchors |
| `clustering` | `clustering: ` | cross-ATS dedup (nomic's documented dedup task) |

## Widths (Matryoshka)

Vectors are sliced to the target width and then L2-normalised. A narrower
width saves storage and compare cost, **not** encode cost, because the
encoder always runs at full width.

| Workload | Width | Why |
|---|---|---|
| `watcher`, `search`, `neural_judge`, `bestjobs`, `posting`, `skill_terms` | 768 | Thresholds and operating points were calibrated at 768 |
| `seniority`, `classification` | 384 | Process default; not calibrated against a threshold |
| `dedup`, `skills` | 128 | Stored per posting, compared pairwise |
| `ultra_fast` | 64 | Opt-in |

Resolution order: explicit `dim=` > `using_dimension()` thread override >
workload default > process default (`SEMANTIC_DIMENSION` / `[semantic]
dimension`, 384). `resolve_dynamic_dimension(auto_scale=True)` narrows the
width for large batches or low memory. Thresholded scoring **must** pass
`auto_scale=False`, because a narrower slice moves the score scale.
`.bestjobs --dim N` overrides the judge width per call.

## What uses it

| Caller | Engine call | Width / task |
|---|---|---|
| Job watchers (`job_service.semantic_filter_items`, `semantic_similarity_score_max`) | `encode` query vs docs | 768, query/document |
| `.bestjobs` neural judge (`job_match.judge_jobs_neural`) | `score_resume_fit_batch` | 768 unless `--dim` |
| Posting boilerplate cut (`posting_classifier`) | `classify_posting_piece` / `filter_boilerplate`: posting head at 0.80 | 768, classification |
| Resume keyword ranking (`structured.extract_listing_keywords`) | `score_skill_terms`: +2 to the top 40 candidates with margin ≥ 0.02 | 768, classification |
| Cross-ATS dedup (`jba.semantic_dedup`) | `compute_job_embeddings` on boilerplate-stripped text | 128, clustering |
| Seniority (`job_level.classify_title_neural`) | `classify_seniority`: seniority head, anchor fallback | 384, classification |

Trained heads live at `models/{seniority,posting}_encoder/master_matryoshka_weights.pt`
(W ∈ ℝ^{C×768}, sliced per width). `using_task()` / `predict_task()` switch
between them.

### Measured limits

- **Skill-term margin** (skill anchor − generic-term anchor): held-out AUC is
  0.77. The 0.94 figure on the anchor-tuning set was overfit. At 0.02 the
  margin passes 40% of real skills and 4% of generic posting words. It is a
  ranking nudge, not a tagger.
- **The seniority head is not wired into role filters.** On 4,000 archived
  titles, 2,631 carry no level marker. The rules call those `mid`, while the
  head scatters them across all six tiers at 0.2–0.4 confidence (for example,
  "Administrative Coordinator" comes out as `staff`). The rule-based
  classifier stays authoritative; the neural path is for explicit callers.
- **Dedup threshold 0.92** in `semantic_dedup` is uncalibrated and unwired.
  No running code reads it (see `jba/__init__.py`).

## Thresholds

Stored watcher thresholds are raw cosines on the **nomic @768** scale
(`services.semantic.thresholds`).

| Setting | Default | Was (MiniLM) |
|---|---|---|
| channel `semantic_threshold` | 0.55 | 0.30 |
| channel `ats_semantic_threshold` | 0.49 | 0.20 |
| `[semantic] threshold` (single-item callers) | 0.69 | 0.55 |

**Migration.** MiniLM and nomic score on different scales. MiniLM ran about
0.08–0.45 and nomic about 0.42–0.62 on the same postings, so a threshold
carried across unchanged means a different filter. `_MINILM_TO_NOMIC` maps
each MiniLM threshold to the nomic value that keeps the same share of postings
(equal keep rate over 1,500 archived postings × 6 channels, taking the median
across channels). `RuntimeStore.load()` applies it once to every stored
channel threshold and writes `"semantic_scale": "nomic-embed-text-v1.5@768"`
into `.bot_state.json`, so later loads leave the values alone.

**Display scale.** The panel and threshold modal show a rescaled number where
each field's default reads **0.5** (`to_display` / `from_display`: piecewise
linear through (0, 0), (default, 0.5), (1, 1)). Lower means more results,
higher means stricter. Typed values are converted back before storing. Only
the modal ever sees the display number.

## Continuous & Iterative Head Training

Classification heads can be trained and fine-tuned dynamically using `services.semantic.head_trainer.SemanticHeadManager` (`get_head_manager()`):

1. **Storage Structure**:
   - Builtin heads reside in `models/{seniority,posting}_encoder/`.
   - Custom heads reside in `data/semantic_heads/<head_name>/` and are automatically registered by `SemanticEngine`.
   - Each head stores:
     - `head_meta.json`: metadata, classes, train/val counts, and evaluation metrics per Matryoshka dimension.
     - `dataset.jsonl`: labeled text pairs (`text`, `label`, `split`).
     - `nomic_embeddings_cache_768.pt`: precomputed 768-d unnormalized embeddings.
     - `master_matryoshka_weights.pt`: linear weight matrix $W \in \mathbb{R}^{C \times 768}$ and bias $b \in \mathbb{R}^C$.
2. **Warm-Start Continuous Fine-Tuning**:
   - `train_head(..., warm_start=True)` matches existing classes with previously trained weights and initializes new classes with Kaiming uniform.
   - Jointly optimizes cross-entropy loss across all 6 Matryoshka dimensions `[768, 512, 384, 256, 128, 64]` with inverse-frequency class weights.
   - Saves artifacts and executes zero-downtime hot reloading directly into `SemanticEngine.load_task_weights()`.
3. **MCP Tool Access**:
   AI agents can manage heads directly through 5 dedicated MCP tools:
   - `list_semantic_heads`: Inspect active heads, dataset sizes, and multi-dimensional accuracy/F1.
   - `get_head_details`: Examine complete metadata and evaluation breakdown per dimension.
   - `ingest_head_data`: Append labeled examples with automated deduplication and 80/20 train/val splitting.
   - `train_semantic_head`: Run iterative multi-dimension training cycle with hot-reloading.
   - `classify_with_head`: Perform neural inference at any Matryoshka width (default: 384-d).

## Tests

```bash
py -3 -m pytest tests/test_semantic_engine.py tests/test_semantic_thresholds.py tests/test_seniority_nomic_only.py tests/test_posting_classifier.py tests/test_semantic_dedup.py tests/test_dynamic_dimension_resizing.py tests/test_nomic_all_edge_cases.py
```

`test_semantic_engine.RealModel` loads the pinned checkpoint and skips on a
host that can't.

CI's main job has no torch, so these skip there. `.github/workflows/semantic.yml`
installs the stack and runs them with `REQUIRE_SEMANTIC_MODEL=1`, which turns a
model-unavailable skip into a failure (`tests/conftest.py`). It runs when semantic
code, the heads or these tests change, and weekly.
