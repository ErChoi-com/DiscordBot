import sys
from pathlib import Path

from services.resumes import posting_classifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402


def test_classifier_fails_open_without_an_artifact(monkeypatch):
    """No head at all: the description passes through byte-for-byte."""
    monkeypatch.setattr(posting_classifier, "load_posting_classifier", lambda: None)
    text = "Build Python services. Equal opportunity employer."
    assert posting_classifier.retain_resume_relevant_text(text, use_engine=False) == text


def test_classifier_removes_only_high_confidence_boilerplate(monkeypatch):
    class Tokenizer:
        def __call__(self, pieces, **kwargs):
            return {"input_ids": pieces, "attention_mask": pieces}

    class Model:
        def __call__(self, **kwargs):
            import torch
            return torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 8.0]])

    monkeypatch.setattr(
        posting_classifier,
        "load_posting_classifier",
        lambda: (Model(), Tokenizer(), posting_classifier.LABELS, 128),
    )
    text = "Build Python services. Equal opportunity employer."
    assert (
        posting_classifier.retain_resume_relevant_text(text, use_engine=False)
        == "Build Python services."
    )


def test_classifier_drops_all_boilerplate_when_every_piece_is_confidently_boilerplate(monkeypatch):
    class Tokenizer:
        def __call__(self, pieces, **kwargs):
            return {"input_ids": pieces, "attention_mask": pieces}

    class Model:
        def __call__(self, **kwargs):
            import torch
            return torch.tensor([[0.0, 0.0, 0.0, 10.0], [0.0, 0.0, 0.0, 10.0]])

    monkeypatch.setattr(
        posting_classifier,
        "load_posting_classifier",
        lambda: (Model(), Tokenizer(), posting_classifier.LABELS, 128),
    )
    text = "Equal opportunity employer. We value work-life balance."
    assert (
        posting_classifier.retain_resume_relevant_text(
            text, threshold=0.5, use_engine=False
        )
        == ""
    )


def test_default_threshold_is_calibrated_to_point_seven():
    assert posting_classifier.DEFAULT_THRESHOLD == 0.70


def test_snap_to_word_boundary_expands_subwords():
    text = "Streamed continuous Kafka data to Altera FPGA with custom STM32-based controller."
    # 'Ka' at 20:22 should expand to 'Kafka'
    assert posting_classifier._snap_to_word_boundary(text, 20, 22) == "Kafka"
    # 'PG' at 41:43 in FPGA should expand to 'FPGA'
    assert posting_classifier._snap_to_word_boundary(text, 41, 43) == "FPGA"
    # 'STM32' should strip -based
    assert posting_classifier._snap_to_word_boundary(text, 58, 63) == "STM32"


def test_extract_posting_terms_and_skills(monkeypatch):
    import torch

    class Tokenizer:
        def __call__(self, pieces, **kwargs):
            # 6 tokens: [CLS, Python, and, Kafka, ., SEP]
            offsets = torch.tensor([
                [[0, 0], [0, 6], [7, 10], [11, 16], [16, 17], [0, 0]]
            ])
            return {
                "input_ids": torch.zeros((1, 6), dtype=torch.long),
                "attention_mask": torch.ones((1, 6), dtype=torch.long),
                "offset_mapping": offsets,
            }

    class Model:
        def __call__(self, **kwargs):
            # Piece logits: SKILL_DUTY
            piece_logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
            # Term tags: [0, B-TERM (1), 0, B-TERM (1), 0, 0]
            term_logits = torch.zeros((1, 6, 3))
            term_logits[0, 1, 1] = 10.0  # Python -> B-TERM
            term_logits[0, 3, 1] = 10.0  # Kafka -> B-TERM
            return piece_logits, term_logits

    monkeypatch.setattr(
        posting_classifier,
        "load_posting_classifier",
        lambda: (Model(), Tokenizer(), posting_classifier.LABELS, 128),
    )
    sample_text = "Python and Kafka."
    terms = posting_classifier.extract_posting_terms(sample_text)
    assert "Python" in terms
    assert "Kafka" in terms

    # extract_resume_skills calls extract_posting_terms
    skills = posting_classifier.extract_resume_skills(sample_text)
    assert skills == terms


def test_asymmetric_focal_loss_multiplier():
    import torch
    from scripts.posting_train import AsymmetricFocalLoss

    loss_fn = AsymmetricFocalLoss(gamma=2.0, asym_fp_penalty=2.5)

    # 1. Target is SKILL_DUTY (0), but prediction is BOILERPLATE (3)
    content_wrong_logits = torch.tensor([[-5.0, -5.0, -5.0, 5.0]])
    target_content = torch.tensor([0])
    loss_penalized = loss_fn(content_wrong_logits, target_content).item()

    # 2. Same logits and loss without penalty (asym_fp_penalty=1.0)
    loss_fn_baseline = AsymmetricFocalLoss(gamma=2.0, asym_fp_penalty=1.0)
    loss_baseline = loss_fn_baseline(content_wrong_logits, target_content).item()

    assert abs(loss_penalized - 2.5 * loss_baseline) < 1e-4

    # 3. If prediction is correct (not BP), penalty is NOT applied
    content_correct_logits = torch.tensor([[5.0, -5.0, -5.0, -5.0]])
    loss_correct = loss_fn(content_correct_logits, target_content).item()
    loss_correct_base = loss_fn_baseline(content_correct_logits, target_content).item()
    assert abs(loss_correct - loss_correct_base) < 1e-6


def test_dual_backbone_posting_encoder_forward():
    import torch
    import torch.nn as nn
    from scripts.posting_train import PostingEncoder

    # Mock BGE 384-d base encoder
    class MockBGE(nn.Module):
        def __init__(self):
            super().__init__()
            self.name_or_path = "BAAI/bge-small-en-v1.5"
            self.config = type("Config", (), {"hidden_size": 384})()

        def forward(self, input_ids, attention_mask):
            b, s = input_ids.shape
            return type("Out", (), {"last_hidden_state": torch.randn(b, s, 384)})()

    # Mock Nomic 768-d base encoder
    class MockNomic(nn.Module):
        def __init__(self):
            super().__init__()
            self.name_or_path = "nomic-ai/nomic-embed-text-v1.5"
            self.config = type("Config", (), {"hidden_size": 768})()

        def forward(self, input_ids, attention_mask):
            b, s = input_ids.shape
            return type("Out", (), {"last_hidden_state": torch.randn(b, s, 768)})()

    # Test BGE model (384-d, no Matryoshka slicing)
    encoder_bge = PostingEncoder(MockBGE(), matryoshka_dim=384)
    assert encoder_bge.feature_dim == 384
    assert not encoder_bge.is_matryoshka

    ids = torch.randint(0, 100, (2, 8))
    mask = torch.ones((2, 8), dtype=torch.long)
    p_bge, t_bge = encoder_bge(ids, mask)
    assert p_bge.shape == (2, 4)
    assert t_bge.shape == (2, 8, 3)

    # Test Nomic model (768-d sliced down to 384-d with L2 normalization)
    encoder_nom = PostingEncoder(MockNomic(), matryoshka_dim=384)
    assert encoder_nom.feature_dim == 384
    assert encoder_nom.is_matryoshka

    p_nom, t_nom = encoder_nom(ids, mask)
    assert p_nom.shape == (2, 4)
    assert t_nom.shape == (2, 8, 3)


def test_content_loss_evaluation_at_threshold_point_seven():
    from scripts.posting_train import eval_content_loss

    # 10 rows: 8 content pieces (SKILL_DUTY, ROLE_FACTS), 2 boilerplate
    rows = [
        {"text": "Lead distributed systems development with Python and Kafka.", "label": "SKILL_DUTY"},
        {"text": "Deploy services to AWS ECS using Terraform.", "label": "SKILL_DUTY"},
        {"text": "Manage Postgres databases and Redis caching layer.", "label": "SKILL_DUTY"},
        {"text": "Collaborate with cross-functional product design team.", "label": "SKILL_DUTY"},
        {"text": "Bachelor's degree in Computer Science or equivalent experience.", "label": "ROLE_FACTS"},
        {"text": "Minimum 5 years of backend engineering experience required.", "label": "ROLE_FACTS"},
        {"text": "Experience with high-throughput distributed microservices.", "label": "ROLE_FACTS"},
        {"text": "Strong communication and technical leadership skills.", "label": "ROLE_FACTS"},
        {"text": "We are an equal opportunity employer committed to diversity.", "label": "BOILERPLATE"},
        {"text": "Comprehensive health, dental, and 401(k) retirement benefits.", "label": "BOILERPLATE"},
    ]

    # Probs: BP is index 3.
    # Content rows have very low P(BP) (0.01), except row 0 slightly elevated (0.20), none >= 0.70.
    # Boilerplate rows have P(BP) = 0.95.
    probs = [
        [0.70, 0.05, 0.05, 0.20],
        [0.85, 0.05, 0.05, 0.05],
        [0.85, 0.05, 0.05, 0.05],
        [0.85, 0.05, 0.05, 0.05],
        [0.10, 0.80, 0.05, 0.05],
        [0.10, 0.80, 0.05, 0.05],
        [0.10, 0.80, 0.05, 0.05],
        [0.10, 0.80, 0.05, 0.05],
        [0.01, 0.01, 0.03, 0.95],
        [0.01, 0.01, 0.03, 0.95],
    ]

    res = eval_content_loss(rows, probs, threshold=0.70)
    assert res["threshold"] == 0.70
    assert res["wrong_pieces"] == 0
    assert res["content_char_loss"] == 0.0
    assert res["passes_safety"] is True
    assert res["boilerplate_removed"] == 1.0


def test_nomic_head_decides_before_the_minilm_artifact(monkeypatch):
    """nomic answers, so the MiniLM artifact is never even loaded.

    Ordering is the whole point of the change: the nomic path used to sit
    behind `use_engine=False` AND behind a successful MiniLM load, so on any
    host carrying posting_encoder.pt it never ran at all.
    """
    loads: list[int] = []

    def _explode():
        loads.append(1)
        raise AssertionError("MiniLM must not be consulted when nomic answered")

    monkeypatch.setattr(posting_classifier, "load_posting_classifier", _explode)
    monkeypatch.setattr(
        posting_classifier,
        "_nomic_boilerplate_mask",
        lambda pieces, threshold, company_context_threshold=None: [True, False],
    )
    text = "Build Python services. Equal opportunity employer."
    assert posting_classifier.retain_resume_relevant_text(text) == "Build Python services."
    assert loads == []


def test_minilm_takes_over_when_the_nomic_head_is_unavailable(monkeypatch):
    """A host without the nomic backend still gets boilerplate removal."""
    import torch

    class Tokenizer:
        def __call__(self, pieces, **kwargs):
            return {"input_ids": pieces, "attention_mask": pieces}

    class Model:
        def __call__(self, **kwargs):
            return torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 8.0]])

    monkeypatch.setattr(
        posting_classifier, "_nomic_boilerplate_mask", lambda pieces, threshold, company_context_threshold=None: None
    )
    monkeypatch.setattr(
        posting_classifier,
        "load_posting_classifier",
        lambda: (Model(), Tokenizer(), posting_classifier.LABELS, 128),
    )
    text = "Build Python services. Equal opportunity employer."
    assert posting_classifier.retain_resume_relevant_text(text) == "Build Python services."


def test_the_two_heads_keep_separate_thresholds():
    """Measured on the same 9,332-piece gold split (test_split.jsonl):

        MiniLM      @0.70   9.2% of boilerplate removed, 0.0037 content loss
        nomic @768  @0.70  15.7% removed, 0.0169 content loss
        nomic @768  @0.80   7.3% removed, 0.0052 content loss

    The two heads are calibrated differently, so one shared number would mean
    whichever head loaded silently decided how much of the posting survived.

    nomic now sits at 0.60, below both: the gold "content loss" above counts
    Haiku's ROLE_FACTS labels on EEO/benefits copy as content, and a hand
    audit of 150 live postings found 0.60 drops no real JD tool.
    """
    assert posting_classifier.DEFAULT_THRESHOLD == 0.70
    assert posting_classifier.NOMIC_THRESHOLD == 0.60
    assert posting_classifier.NOMIC_DIM == 768


def test_nomic_head_really_separates_boilerplate_from_duties():
    """End to end through the real nomic weights -- no fakes.

    Skipped rather than failed where the backend is absent, because that is a
    host capability, not a defect in this module.
    """
    import pytest

    duty = "You will own the CI/CD pipeline and write Python services."
    eeo = (
        "Acme is an equal opportunity employer and will consider all applicants "
        "without regard to age, ancestry, citizenship, colour, religion, sex, or "
        "sexual orientation, in accordance with applicable law."
    )
    mask = posting_classifier._nomic_boilerplate_mask(
        [duty, eeo], posting_classifier.NOMIC_THRESHOLD
    )
    if mask is None:
        pytest.skip("nomic posting head unavailable on this host")
    assert mask == [True, False], mask


def test_company_copy_leaves_only_the_bullet_prompt_text(monkeypatch):
    """Company copy goes only when asked for: the bullet prompt drops it
    (the writer echoed it into bullet tails), every other caller keeps it.

    Pinned to the linear head: a duty followed by company copy is an order
    real postings almost never use, and the context head reads position (it
    gives this company sentence only 0.53 here, 0.94 when it opens the
    posting). The context head's version of this test uses a real order.
    """
    import pytest

    monkeypatch.setattr(posting_classifier, "_context_head", lambda: None)

    duty = "You will own the CI/CD pipeline and write Python services."
    company = (
        "Founded in 1974, Acme Robotics builds autonomous warehouse systems "
        "for retailers across North America."
    )
    mask = posting_classifier._nomic_boilerplate_mask(
        [duty, company], posting_classifier.NOMIC_THRESHOLD
    )
    if mask is None:
        pytest.skip("nomic posting head unavailable on this host")
    assert mask == [True, True], mask
    text = f"{duty} {company}"
    assert posting_classifier.retain_resume_relevant_text(text) == text
    assert posting_classifier.retain_resume_relevant_text(text, drop_company_context=True) == duty


def test_context_features_read_each_pieces_neighbours():
    """[e, e_prev, e_next, posting mean], zeros past either edge."""
    import torch

    from services.resumes import posting_context

    d = posting_context.DIM
    e = torch.nn.functional.normalize(torch.randn(3, d), dim=-1)
    x = posting_context.context_features(e)
    assert x.shape == (3, 4 * d)
    assert torch.allclose(x[:, :d], e)
    assert torch.equal(x[0, d:2 * d], torch.zeros(d))
    assert torch.allclose(x[1, d:2 * d], e[0]) and torch.allclose(x[2, d:2 * d], e[1])
    assert torch.allclose(x[0, 2 * d:3 * d], e[1]) and torch.allclose(x[1, 2 * d:3 * d], e[2])
    assert torch.equal(x[2, 2 * d:3 * d], torch.zeros(d))
    mean = torch.nn.functional.normalize(e.mean(0), dim=0)
    assert all(torch.allclose(x[i, 3 * d:], mean) for i in range(3))


def test_training_features_are_the_production_features():
    """The lab script builds its training rows per posting with the same
    function production calls on one posting, so a piece never trains on a
    neighbour from another posting."""
    import sys
    from pathlib import Path

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import posting_head_context

    from services.resumes import posting_context

    d = posting_context.DIM
    rows = [{"pid": "a", "idx": 0, "text": "a0"}, {"pid": "a", "idx": 1, "text": "a1"},
            {"pid": "a", "idx": 2, "text": "a2"}, {"pid": "b", "idx": 0, "text": "b0"},
            {"pid": "b", "idx": 1, "text": "b1"}, {"pid": "solo:9", "idx": 0, "text": "s"}]
    emb = {r["text"]: torch.nn.functional.normalize(torch.randn(d), dim=0) for r in rows}
    x = posting_head_context.features(rows, emb, "ctx")
    for pid, span in (("a", slice(0, 3)), ("b", slice(3, 5)), ("solo:9", slice(5, 6))):
        own = torch.stack([emb[r["text"]] for r in rows[span]])
        assert torch.allclose(x[span], posting_context.context_features(own)), pid


def test_context_head_artifact_round_trips_and_refuses_another_encoder(tmp_path):
    import pytest
    import torch

    from services.resumes import posting_context

    torch.manual_seed(0)
    members = [posting_context.make_mlp().eval() for _ in range(2)]
    path = tmp_path / posting_context.ARTIFACT_NAME
    thresholds = {"BOILERPLATE": 0.81, "COMPANY_CONTEXT": 0.9}
    posting_context.save_context_head(path, [m.state_dict() for m in members], thresholds, {"note": "t"})

    head = posting_context.load_context_head(path)
    assert head.thresholds == thresholds
    e = torch.nn.functional.normalize(torch.randn(4, posting_context.DIM), dim=-1)
    x = posting_context.context_features(e)
    with torch.no_grad():
        expected = torch.stack([torch.softmax(m(x), -1) for m in members]).mean(0)
    assert torch.allclose(head.probabilities(e), expected, atol=1e-6)
    labels = [label for label, _ in head.predict(e)]
    assert labels == [posting_context.CLASSES[int(c)] for c in expected.argmax(-1)]

    data = torch.load(path, weights_only=True)
    data["encoder"]["revision"] = "some-other-revision"
    other = tmp_path / "other.pt"
    torch.save(data, other)
    with pytest.raises(ValueError, match="encoder"):
        posting_context.load_context_head(other)


def test_each_head_brings_its_own_thresholds(monkeypatch):
    """nomic_threshold=None means the deciding head's operating point; an
    explicit number still overrides it (resume_trials sweeps rely on that)."""
    from services.resumes import posting_context

    seen = []
    monkeypatch.setattr(
        posting_classifier,
        "_nomic_boilerplate_mask",
        lambda pieces, threshold, company_context_threshold=None: seen.append(
            (threshold, company_context_threshold)
        ) or [True] * len(pieces),
    )
    text = "Build Python services. Equal opportunity employer."

    def run():
        seen.clear()
        posting_classifier.retain_resume_relevant_text(text)
        posting_classifier.retain_resume_relevant_text(text, drop_company_context=True)
        posting_classifier.retain_resume_relevant_text(text, nomic_threshold=0.5)
        return list(seen)

    monkeypatch.setattr(posting_classifier, "_context_head", lambda: None)
    assert run() == [(0.60, None), (0.60, 0.75), (0.5, None)]
    head = posting_context.ContextHead([posting_context.make_mlp()], {"BOILERPLATE": 0.83, "COMPANY_CONTEXT": 0.91})
    monkeypatch.setattr(posting_classifier, "_context_head", lambda: head)
    assert run() == [(0.83, None), (0.83, 0.91), (0.5, None)]


def test_trained_context_head_separates_boilerplate_and_company_copy(monkeypatch):
    """End to end through real nomic vectors and the trained ensemble.

    Skipped where the lab artifact or the nomic backend is absent.
    """
    from pathlib import Path

    import pytest

    from services.resumes import posting_context

    path = Path(__file__).resolve().parents[1] / ".resume_lab" / "boilerplate" / "heads" / "posting_ctx" / posting_context.ARTIFACT_NAME
    if not path.is_file():
        pytest.skip("no trained context head in the lab")
    head = posting_context.load_context_head(path)
    monkeypatch.setattr(posting_classifier, "_context_head", lambda: head)
    duty = "You will own the CI/CD pipeline and write Python services."
    eeo = (
        "Acme is an equal opportunity employer and will consider all applicants "
        "without regard to age, ancestry, citizenship, colour, religion, sex, or "
        "sexual orientation, in accordance with applicable law."
    )
    company = (
        "Founded in 1974, Acme Robotics builds autonomous warehouse systems "
        "for retailers across North America."
    )
    bp, cc = posting_classifier.active_thresholds()
    mask = posting_classifier._nomic_boilerplate_mask([company, duty, eeo], bp, cc)
    if mask is None:
        pytest.skip("nomic backend unavailable on this host")
    assert mask == [False, True, False], mask
    assert posting_classifier._nomic_boilerplate_mask([company, duty, eeo], bp) == [True, True, False]
    text = f"{company} {duty} {eeo}"
    assert posting_classifier.retain_resume_relevant_text(text) == f"{company} {duty}"
    assert posting_classifier.retain_resume_relevant_text(text, drop_company_context=True) == duty


# ── templates ────────────────────────────────────────────────────────────────

_DELIMS = " \t\r\n,.;:()[]{}\"'`!?—\\/-"   # the snap's own delimiters


def _spans(rng):
    words = ["Kafka", "FPGA", "STM32", "C++", "Node.js", "CI/CD", "k8s", "PyTorch", "é", "x"]
    text = "".join(rng.choice(words) + rng.choice([" ", ", ", " (", ") ", "/", "-", ".", "—", ""])
                   for _ in range(rng.randint(1, 8)))
    a = rng.randint(0, len(text))
    return text, a, rng.randint(a, len(text))


def test_a_snapped_span_is_whole_words_around_what_was_tagged():
    """The result is part of the text, starts and ends on a word, and keeps
    every non-delimiter character the tagger's span covered."""
    def whole(case, out):
        text, a, b = case
        core = text[a:b].strip(_DELIMS)
        assert out == out.strip(_DELIMS), "starts or ends on a delimiter"
        assert out in text, "is not part of the text"
        assert core in out, f"lost {core!r}"

    P.postcondition(lambda case: posting_classifier._snap_to_word_boundary(*case), _spans, whole, seeds=range(400))
