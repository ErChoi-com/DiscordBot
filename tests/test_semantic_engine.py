"""SemanticEngine: nomic-embed-text-v1.5 through sentence-transformers.

Two layers. The first patches only `_backend_encode` (the one call into the
model), so task prefixing, Matryoshka slicing, normalisation, caching,
anchors and the heads all run for real on known vectors. The second loads the
pinned checkpoint and checks the behaviour callers rely on; it skips on a host
where the model cannot load.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from services.semantic.engine import SemanticEngine, get_semantic_engine, task_prefix
from services.semantic.prompts import (
    DEFAULT_EMBEDDING_DIM,
    HF_MODEL_REVISION,
    SENIORITY_LABELS,
    TASK_CLASSIFICATION,
    TASK_CLUSTERING,
    TASK_SEARCH_DOC,
    TASK_SEARCH_QUERY,
)


def _fake_backend(calls: list[list[str]]):
    """A deterministic 768-d 'model' that records the prefixed texts it saw."""

    def encode(prefixed, batch_size):
        calls.append(list(prefixed))
        rows = []
        for text in prefixed:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            rows.append(rng.standard_normal(768).astype(np.float32) * 3.0)
        return np.vstack(rows)

    return encode


class EngineMechanics(unittest.TestCase):
    def setUp(self):
        self.engine = SemanticEngine()
        self.calls: list[list[str]] = []
        patcher = patch.object(self.engine, "_backend_encode", side_effect=_fake_backend(self.calls))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_singleton_accessor(self):
        self.assertIs(get_semantic_engine(), get_semantic_engine())

    def test_revision_is_pinned_to_a_commit(self):
        # A branch name would let a silent upstream push change every vector
        # the heads and thresholds were calibrated on.
        self.assertRegex(HF_MODEL_REVISION, r"^[0-9a-f]{40}$")

    def test_each_task_gets_its_documented_prefix(self):
        for task, prefix in (
            (TASK_SEARCH_QUERY, "search_query: "),
            (TASK_SEARCH_DOC, "search_document: "),
            (TASK_CLASSIFICATION, "classification: "),
            (TASK_CLUSTERING, "clustering: "),
        ):
            self.assertEqual(task_prefix(task), prefix)
            self.engine.encode(["Backend engineer"], dim=768, task_type=task)
            self.assertEqual(self.calls[-1], [f"{prefix}Backend engineer"])

    def test_matryoshka_slice_then_normalise(self):
        full = self.engine.encode(["Firmware intern", "Data analyst"], dim=768, normalize=False)
        for dim in (512, 384, 256, 128, 64):
            vecs = self.engine.encode(["Firmware intern", "Data analyst"], dim=dim)
            self.assertEqual(vecs.shape, (2, dim))
            np.testing.assert_allclose(np.linalg.norm(vecs, axis=-1), 1.0, atol=1e-5)
            # The slice of the raw vector, renormalised -- not a re-projection.
            expected = full[:, :dim] / np.linalg.norm(full[:, :dim], axis=-1, keepdims=True)
            np.testing.assert_allclose(vecs, expected, atol=1e-5)

    def test_rejects_unsupported_width(self):
        with self.assertRaises(ValueError):
            self.engine.encode(["x"], dim=300)

    def test_single_text_cache_is_keyed_by_task_and_dim(self):
        a = self.engine.encode("Unique cache probe", dim=384)
        b = self.engine.encode("Unique cache probe", dim=384)
        self.assertEqual(len(self.calls), 1)
        np.testing.assert_array_equal(a, b)
        self.engine.encode("Unique cache probe", dim=256)
        self.engine.encode("Unique cache probe", dim=384, task_type=TASK_SEARCH_QUERY)
        self.assertEqual(len(self.calls), 3)

    def test_unavailable_model_returns_none(self):
        with patch.object(self.engine, "_backend_encode", return_value=None):
            self.assertIsNone(self.engine.encode(["x"], dim=768))
            self.assertIsNone(self.engine.score_skill_terms(["python"]))
            self.assertEqual(self.engine.score_resume_fit("a", "b"), 0.5)

    def test_anchors_embedded_once_and_sliced_per_width(self):
        wide = self.engine._get_bp_anchors_for_dim(768)
        encodes_after_first = len(self.calls)
        narrow = self.engine._get_bp_anchors_for_dim(128)
        self.assertEqual(len(self.calls), encodes_after_first, "a narrower width must not re-encode")
        self.assertTrue(all(t.startswith("classification: ") for t in self.calls[0]))
        self.assertEqual(narrow.shape, (2, 128))
        np.testing.assert_allclose(np.linalg.norm(narrow, axis=-1), 1.0, atol=1e-5)
        raw = self.engine._master_anchors["bp"][0]
        np.testing.assert_allclose(
            narrow, raw[:, :128] / np.linalg.norm(raw[:, :128], axis=-1, keepdims=True), atol=1e-5
        )
        self.assertEqual(wide.shape, (2, 768))

    def test_dedup_uses_clustering_task_and_caller_text(self):
        jobs = [{"title": "Dev", "description": "EEO boilerplate"}, {"title": "QA"}]
        vecs = self.engine.compute_job_embeddings(jobs, dims=128, text_for=lambda j: f"core:{j['title']}")
        self.assertEqual(vecs.shape, (2, 128))
        self.assertEqual(self.calls[-1], ["clustering: core:Dev", "clustering: core:QA"])

    def test_resume_fit_is_query_against_document(self):
        self.engine.score_resume_fit("my resume", "the job", dim=768)
        flat = [t for call in self.calls for t in call]
        self.assertIn("search_query: my resume", flat)
        self.assertIn("search_document: the job", flat)

    def test_resume_fit_batch_matches_single(self):
        jobs = ["Python backend role", "Nursing shift lead"]
        batch = self.engine.score_resume_fit_batch("Python developer", jobs, dim=768)
        single = [self.engine.score_resume_fit("Python developer", j, dim=768) for j in jobs]
        np.testing.assert_allclose(batch, single, atol=1e-5)

    def test_skill_terms_are_anchor_margins(self):
        margins = self.engine.score_skill_terms(["kubernetes", "benefits"], dim=768)
        anchors = self.engine._get_skill_anchors_for_dim(768)
        vecs = self.engine.encode(["kubernetes", "benefits"], dim=768, task_type=TASK_CLASSIFICATION)
        np.testing.assert_allclose(margins, vecs @ anchors[0] - vecs @ anchors[1], atol=1e-6)

    def test_scoring_workloads_do_not_auto_scale(self):
        # Thresholds are calibrated at 768; a big batch must not narrow them.
        for workload in ("watcher", "neural_judge", "skill_terms"):
            self.assertEqual(
                self.engine.resolve_dynamic_dimension(workload, batch_size=100_000, auto_scale=False), 768
            )

    def test_dimension_context_restores(self):
        self.assertEqual(self.engine.get_dimension(), DEFAULT_EMBEDDING_DIM)
        with self.engine.using_dimension(64):
            self.assertEqual(self.engine.get_dimension(), 64)
        self.assertEqual(self.engine.get_dimension(), DEFAULT_EMBEDDING_DIM)

    def test_inference_threads_bounded(self):
        self.engine.set_inference_threads(0)
        self.assertEqual(self.engine.inference_threads(), 1)
        self.engine.set_inference_threads(3)
        self.assertEqual(self.engine.inference_threads(), 3)


class TrainedHeads(unittest.TestCase):
    """The shipped heads: registered, sliceable, and wired through predict_task."""

    def setUp(self):
        self.engine = SemanticEngine()
        if not {"seniority", "posting"} <= set(self.engine.get_registered_tasks()):
            self.skipTest("trained head weights not present in models/")

    def test_heads_slice_to_every_width(self):
        for dim in (768, 384, 128):
            w, b, labels = self.engine.get_task_weights("seniority", dim=dim)
            self.assertEqual(w.shape, (6, dim))
            self.assertEqual(labels, list(SENIORITY_LABELS))
            w, b, labels = self.engine.get_task_weights("posting", dim=dim)
            self.assertEqual(w.shape, (4, dim))
            self.assertEqual(labels, ["SKILL_DUTY", "BOILERPLATE", "ROLE_FACTS", "COMPANY_CONTEXT"])

    def test_predict_task_defaults_to_active_task(self):
        calls: list[list[str]] = []
        with patch.object(self.engine, "_backend_encode", side_effect=_fake_backend(calls)):
            with self.engine.using_task("posting", dim=128):
                label, prob = self.engine.predict_task("Build Python services")
            self.assertIn(label, ["SKILL_DUTY", "BOILERPLATE", "ROLE_FACTS", "COMPANY_CONTEXT"])
            self.assertTrue(0.0 <= prob <= 1.0)
            self.assertTrue(calls[-1][0].startswith("classification: "))


class RealModel(unittest.TestCase):
    """Behaviour on the pinned checkpoint itself."""

    @classmethod
    def setUpClass(cls):
        cls.engine = get_semantic_engine()
        if not cls.engine.available():
            raise unittest.SkipTest(f"nomic model unavailable: {cls.engine.unavailable_reason()}")

    def test_backend_is_the_transformer(self):
        self.assertEqual(self.engine.active_backend(), "nomic-transformer")

    def test_relevant_posting_outscores_irrelevant(self):
        query = "software engineering intern python"
        docs = [
            "Software Developer Intern: build Python services and REST APIs with the platform team.",
            "Registered Nurse, night shift, acute care unit. BScN required.",
        ]
        q = self.engine.encode(query, dim=768, task_type=TASK_SEARCH_QUERY)
        d = self.engine.encode(docs, dim=768, task_type=TASK_SEARCH_DOC)
        rel, irrel = d @ q
        self.assertGreater(rel, irrel + 0.05)

    def test_skill_margin_separates_skill_from_generic_word(self):
        margins = dict(zip(
            ["Kubernetes", "PostgreSQL", "benefits", "team"],
            self.engine.score_skill_terms(["Kubernetes", "PostgreSQL", "benefits", "team"]),
        ))
        self.assertGreater(min(margins["Kubernetes"], margins["PostgreSQL"]),
                           max(margins["benefits"], margins["team"]))

    def test_boilerplate_head_drops_eeo_keeps_duty(self):
        chunks = [
            "We are an equal opportunity employer and value diversity. All qualified applicants "
            "will receive consideration without regard to race, religion, or gender.",
            "Design and implement high-throughput REST APIs using Python and FastAPI.",
        ]
        kept = self.engine.filter_boilerplate(chunks)
        self.assertIn(chunks[1], kept)
        self.assertNotIn(chunks[0], kept)

    def test_marked_titles_classify(self):
        self.assertEqual(self.engine.classify_seniority("Software Engineering Intern")[0], "intern")
        self.assertIn(self.engine.classify_seniority("Senior Staff Software Engineer")[0], {"senior", "staff"})


if __name__ == "__main__":
    unittest.main()
