"""The posting term tagger as a resume build runs it (services.resumes.posting_terms).

Three layers. The artifact checks, the Skills and JD gates and the scrape
scrub run on real code with no model. The span decoder runs on nomic's real
tokenizer and skips where it is not cached. The last layer loads the pinned
nomic checkpoint and the lab-trained tagger and runs a posting through the
whole path; it skips on a host that has neither.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from services.resumes import posting_terms as pt
from services.resumes import structured as st
from services.resumes.posting_terms import JDTerm, PostingTerm

ROOT = Path(__file__).resolve().parents[1]
LAB_ARTIFACT = ROOT / ".resume_lab" / "boilerplate" / "heads" / "posting_terms" / pt.ARTIFACT_NAME


@pytest.fixture
def deployed_dir(tmp_path, monkeypatch):
    """An empty model dir the tagger is looked up in, with the lookup cache cleared around the test."""
    monkeypatch.setenv("POSTING_CLASSIFIER_MODEL_PATH", str(tmp_path))
    pt.deployed_term_tagger.cache_clear()
    pt._MEMO.clear()
    pt._PIECE_SPANS.clear()
    yield tmp_path
    pt.deployed_term_tagger.cache_clear()
    pt._MEMO.clear()
    pt._PIECE_SPANS.clear()


def _saved_head(path: Path) -> pt.TermHead:
    torch.manual_seed(0)
    head = pt.TermHead().eval()
    pt.save_term_tagger(path, head.state_dict(), {"note": "test"})
    return head


# --- artifact ---------------------------------------------------------------


def test_artifact_round_trips_to_the_same_outputs(tmp_path):
    path = tmp_path / pt.ARTIFACT_NAME
    head = _saved_head(path)
    loaded = pt.load_term_tagger(path)
    states = torch.randn(1, 12, pt.DIM)
    with torch.inference_mode():
        assert torch.allclose(head(states), loaded(states))
    assert not loaded.training


@pytest.mark.parametrize("field, value", [
    ("format", "posting_term_tagger/0"),
    ("tags", ["O", "B-TOOL", "I-TOOL"]),
    ("max_len", 512),
    ("hidden", 128),
])
def test_artifact_from_another_setup_refuses_to_load(tmp_path, field, value):
    path = tmp_path / pt.ARTIFACT_NAME
    _saved_head(path)
    data = torch.load(path, weights_only=True)
    data[field] = value
    torch.save(data, path)
    with pytest.raises(ValueError):
        pt.load_term_tagger(path)


def test_artifact_trained_on_another_encoder_revision_refuses_to_load(tmp_path):
    path = tmp_path / pt.ARTIFACT_NAME
    _saved_head(path)
    data = torch.load(path, weights_only=True)
    data["encoder"] = {**data["encoder"], "revision": "0" * 40}
    torch.save(data, path)
    with pytest.raises(ValueError, match="encoder"):
        pt.load_term_tagger(path)


def test_no_deployed_tagger_keeps_the_rules_picker(deployed_dir):
    description = (
        "Title: Controls Engineer\nCompany: Acme\nDescription:\n"
        "Program Allen-Bradley PLCs in Studio 5000.\nWork with AutoCAD Electrical and SolidWorks."
    )
    assert pt.deployed_term_tagger() is None
    assert pt.posting_terms(description) is None
    assert st._extract_jd_tools(description, ()) == st._rules_jd_tools(description, ())
    assert st._extract_jd_tools(description, ())  # the rules still find something here


def test_a_corrupt_artifact_falls_back_to_the_rules_and_is_tried_once(deployed_dir, monkeypatch):
    (deployed_dir / pt.ARTIFACT_NAME).write_bytes(b"not a torch file")
    loads = []
    real = pt.load_term_tagger
    monkeypatch.setattr(pt, "load_term_tagger", lambda path: loads.append(path) or real(path))
    assert pt.deployed_term_tagger() is None
    assert pt.posting_terms("Experience with Python.") is None
    assert len(loads) == 1


# --- span decoding on nomic's tokenizer --------------------------------------


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION

    try:
        return AutoTokenizer.from_pretrained(HF_MODEL_ID, revision=HF_MODEL_REVISION, local_files_only=True)
    except Exception as exc:  # not cached on this host
        pytest.skip(f"nomic tokenizer not available: {exc}")


def _tags_for(enc: pt.Encoded, text: str, wanted: dict[str, str]) -> list[int]:
    """Tag the tokens covering each surface substring with the given tag name; O elsewhere."""
    tags = [0] * len(enc.input_ids)
    for sub, name in wanted.items():
        start = text.index(sub)
        end = start + len(sub)
        for i, off in enumerate(enc.offsets):
            if off and off[0] < off[1] and off[0] >= start and off[1] <= end:
                tags[i] = pt.TAGS.index(name)
    return tags


def test_a_term_bert_splits_at_punctuation_comes_out_whole(tokenizer):
    # BERT reads "GD&T" as three words; the tagger can type each differently.
    text = "Read drawings to GD&T standards."
    enc = pt.Encoded(tokenizer, text, [], "classification: ", max_len=None)
    tags = _tags_for(enc, text, {"GD": "B-STANDARD", "&": "B-METHOD", "T": "B-TOOL"})
    probs = [0.9 if pt.TAGS[t] == "B-STANDARD" else 0.4 for t in tags]
    found = pt.spans(enc, tags, text, probs)
    assert [(k, term) for k, term, _ in found] == [("STANDARD", "GD&T")]
    tagged = [p for p, t in zip(probs, tags) if t]
    assert len(tagged) >= 3
    assert found[0][2] == pytest.approx(sum(tagged) / len(tagged))


def test_a_span_tagged_on_part_of_a_word_widens_to_the_word(tokenizer):
    text = "Model parts in SolidWorks daily."
    enc = pt.Encoded(tokenizer, text, [], "classification: ", max_len=None)
    pieces = [i for i, off in enumerate(enc.offsets) if off and text[off[0]:off[1]].lower() in "solidworks"
              and off[0] >= text.index("SolidWorks")]
    assert len(pieces) > 1, "the test needs the tokenizer to split SolidWorks"
    tags = [0] * len(enc.input_ids)
    tags[pieces[0]] = pt.TAGS.index("B-TOOL")
    assert pt.decode(enc, tags, text) == [("TOOL", "SolidWorks")]


def test_a_span_tagged_only_on_a_later_piece_widens_back_to_the_word_start(tokenizer):
    # The tagger tagged "##alcomm" but not "Qu", and "alcomm" reached a Skills line.
    text = "Join Qualcomm as an intern."
    enc = pt.Encoded(tokenizer, text, [], "classification: ", max_len=None)
    at = text.index("Qualcomm")
    pieces = [i for i, off in enumerate(enc.offsets) if off and at <= off[0] < at + len("Qualcomm")]
    assert len(pieces) > 1, "the test needs the tokenizer to split Qualcomm"
    tags = [0] * len(enc.input_ids)
    tags[pieces[-1]] = pt.TAGS.index("B-TOOL")
    assert pt.decode(enc, tags, text) == [("TOOL", "Qualcomm")]


def test_separate_terms_stay_separate(tokenizer):
    text = "Use Python and Docker."
    enc = pt.Encoded(tokenizer, text, [], "classification: ", max_len=None)
    tags = _tags_for(enc, text, {"Python": "B-TOOL", "Docker": "B-TOOL"})
    assert pt.decode(enc, tags, text) == [("TOOL", "Python"), ("TOOL", "Docker")]


# --- aggregation and gates (no model) ----------------------------------------


def test_jdterm_survives_a_pickle_round_trip():
    import pickle

    term = pickle.loads(pickle.dumps(JDTerm("Kubernetes", "TOOL", 0.91)))
    assert (term, term.kind, term.confidence) == ("Kubernetes", "TOOL", 0.91)
    assert isinstance(term, JDTerm)


def test_aggregate_puts_tools_first_then_the_most_repeated():
    per_piece = [
        [("METHOD", "unit testing", 0.99), ("TOOL", "Docker", 0.6)],
        [("TOOL", "python", 0.9), ("TOOL", "Docker", 0.8)],
        [("STANDARD", "ISO 9001", 0.95), ("TOOL", "Python", 0.7)],
        [("TOOL", "Jira", 0.99)],
    ]
    terms = pt.aggregate(per_piece)
    # Docker and python both appear twice; python's mean confidence is higher.
    assert [t.text for t in terms] == ["python", "Docker", "Jira", "ISO 9001", "unit testing"]
    python = next(t for t in terms if t.text == "python")
    assert (python.pieces, python.first) == (2, 1)
    assert python.confidence == pytest.approx(0.8)


def test_skills_line_admits_tagged_tools_but_not_methods_or_weak_acronyms():
    assert "esql" not in st._CURATED_LOWER
    assert st._skills_line_admits(JDTerm("Kubernetes", "TOOL", 0.55))
    assert not st._skills_line_admits(JDTerm("root cause analysis", "METHOD", 0.99))
    assert st._skills_line_admits(JDTerm("ESQL", "TOOL", st.TAGGED_ACRONYM_CONFIDENCE))
    assert not st._skills_line_admits(JDTerm("ESQL", "TOOL", st.TAGGED_ACRONYM_CONFIDENCE - 0.01))
    # A rules term is a plain str: the curated-acronym rule applies as before.
    assert not st._skills_line_admits("ESQL")
    assert st._skills_line_admits("Python")


def _tagged(*items: tuple[str, str]) -> list[PostingTerm]:
    return [PostingTerm(text, kind, 1, 0.9, i) for i, (text, kind) in enumerate(items)]


def test_tagged_jd_tools_gates():
    description = (
        "Title: Kafka Java Developer\nCompany: Northwind Systems\nLocation: Waterloo, Ontario\n"
        "Description:\nBuild Java services on Spring and Postman-tested REST endpoints.\n"
        "A P.Eng is an asset. Northwind is an equal opportunity employer."
    )
    tagged = _tagged(
        ("Java", "TOOL"), ("Kafka", "TOOL"), ("Spring", "TOOL"), ("Postman", "TOOL"), ("REST", "TOOL"),
        ("Northwind", "TOOL"), ("Waterloo", "TOOL"), ("P.Eng", "CREDENTIAL"), ("Docker", "TOOL"),
        ("java", "TOOL"), ("unit testing", "METHOD"), ("Agile", "METHOD"),
    )
    drops: list[tuple[str, str]] = []
    tools = st._tagged_jd_tools(description, tagged, ("Docker",), drops)
    # Java is in the title AND the body; Spring and Postman pass although
    # the rules' skip list holds them. A METHOD passes only when curated.
    assert tools == ["Java", "Spring", "Postman", "Agile"]
    assert all(isinstance(t, JDTerm) for t in tools)
    assert (tools[0].kind, tools[-1].kind) == ("TOOL", "METHOD")
    assert dict(drops) == {
        "Kafka": "title-only", "REST": "concept", "Northwind": "metadata", "Waterloo": "metadata",
        "P.Eng": "credential", "Docker": "anchor", "unit testing": "method",
    }


# --- scrape scrub --------------------------------------------------------------


def test_a_benefits_bullet_does_not_take_the_bullet_list_above_it():
    description = (
        "Requirements\n"
        "- 3+ years building iOS apps in Swift and UIKit\n"
        "- Core Animation and Instruments profiling\n"
        "- Paid time off and a learning budget\n"
        "- Shipped an app to the App Store"
    )
    scrubbed = st._scrub_listing_plumbing(description)
    assert "Swift and UIKit" in scrubbed
    assert "Core Animation" in scrubbed
    assert "Shipped an app" in scrubbed
    assert "Paid time off" not in scrubbed


def test_a_dotted_acronym_still_does_not_end_a_sentence():
    text = "Protected individuals under 8 U.S.C. apply."
    assert [m.end() for m in st._SENTENCE_BREAK.finditer(text)] == []


# --- the real path: nomic + the lab-trained tagger ---------------------------


@pytest.fixture(scope="module")
def engine():
    from services.semantic.engine import get_semantic_engine

    eng = get_semantic_engine()
    if not eng.available():
        pytest.skip(f"nomic not loadable here: {eng.unavailable_reason()}")
    return eng


def test_encode_with_tokens_states_pool_to_the_vector_encode_returns(engine):
    from services.semantic.engine import _unit
    from services.semantic.prompts import TASK_CLASSIFICATION

    texts = ["Maintain Terraform modules for AWS and review pull requests from the team.", "Short piece."]
    vecs, rows = engine.encode_with_tokens(texts, dim=768, task_type=TASK_CLASSIFICATION)
    prefixed = [engine_prefix(TASK_CLASSIFICATION) + t for t in texts]
    reference = _unit(engine._backend_encode(prefixed, 8)[:, :768])
    assert np.allclose(vecs, reference, atol=2e-3)
    for (ids, states), text, ref in zip(rows, texts, reference):
        assert ids == engine._model.tokenizer(engine_prefix(TASK_CLASSIFICATION) + text)["input_ids"]
        assert states.shape == (len(ids), 768)
        # nomic pools by mean: the states this hands the tagger are the ones
        # the sentence vector came from.
        mean = states.float().mean(0).numpy()
        assert np.allclose(mean / np.linalg.norm(mean), ref, atol=2e-3)


def engine_prefix(task_type: str) -> str:
    from services.semantic.engine import task_prefix

    return task_prefix(task_type)


def test_encode_after_encode_with_tokens_is_a_cache_hit(engine, monkeypatch):
    from services.semantic.prompts import TASK_CLASSIFICATION

    texts = ["Calibrate torque sensors on the line (cache test)."]
    vecs, _ = engine.encode_with_tokens(texts, dim=768, task_type=TASK_CLASSIFICATION)

    def boom(*args, **kwargs):
        raise AssertionError("encode() re-ran the model for a text encode_with_tokens just encoded")

    monkeypatch.setattr(engine, "_backend_encode", boom)
    again = engine.encode(texts, dim=768, task_type=TASK_CLASSIFICATION)
    assert np.allclose(again, vecs)


POSTING = (
    "Title: Platform Engineer\nCompany: Northwind Systems\nLocation: Toronto, Ontario\nDescription:\n"
    "About the role\n"
    "You will run our deployment platform and the services on it.\n"
    "Requirements\n"
    "- 3+ years running Kubernetes clusters in production\n"
    "- Infrastructure as code with Terraform on AWS\n"
    "- Strong Python scripting; Go is a plus\n"
    "- Paid time off and an annual learning budget\n"
    "Northwind Systems is an equal opportunity employer."
)


def test_a_posting_runs_through_the_tagger_in_one_encoder_pass(engine, deployed_dir, monkeypatch):
    if not LAB_ARTIFACT.is_file():
        pytest.skip("lab tagger artifact not present")
    shutil.copy(LAB_ARTIFACT, deployed_dir / pt.ARTIFACT_NAME)
    assert pt.deployed_term_tagger() is not None

    passes = []
    real_backend, real_tokens = engine._backend_encode, engine.encode_with_tokens
    monkeypatch.setattr(engine, "_backend_encode", lambda *a, **k: passes.append("pooled") or real_backend(*a, **k))
    monkeypatch.setattr(engine, "encode_with_tokens", lambda *a, **k: passes.append("tokens") or real_tokens(*a, **k))
    engine._embedding_cache.clear()

    tools = st._extract_jd_tools(POSTING, ())
    assert passes == ["tokens"]
    lowered = [t.lower() for t in tools]
    # The tagger's span can carry a head noun ("Kubernetes clusters").
    for wanted in ("kubernetes", "terraform", "aws", "python"):
        assert any(wanted in t for t in lowered), tools
    assert not any(bad in t for t in lowered for bad in ("northwind", "toronto", "paid time", "learning budget"))
    assert all(isinstance(t, JDTerm) for t in tools)

    # The no-LLM keyword fallback reads the same memoised tags: no second
    # tagger pass. (Its pooled passes encode short candidate words for the
    # skill-anchor margin, not the posting.)
    keywords = [k.lower() for k in st.extract_listing_keywords(POSTING, ())]
    assert passes.count("tokens") == 1
    assert "terraform" in keywords and any("kubernetes" in k for k in keywords), keywords


def test_concurrent_builds_all_get_the_tagger(engine, deployed_dir):
    """Builds run on several workers at once; sharing nomic's fast tokenizer
    between them raised "Already borrowed" and dropped half the postings of
    a trial run back to the rules picker."""
    import threading

    if not LAB_ARTIFACT.is_file():
        pytest.skip("lab tagger artifact not present")
    shutil.copy(LAB_ARTIFACT, deployed_dir / pt.ARTIFACT_NAME)
    from services.semantic.prompts import TASK_CLASSIFICATION

    postings = [POSTING.replace("Terraform", f"Terraform {i}") + f"\nShip feature {i} to production weekly."
                for i in range(8)]
    results: dict[int, object] = {}
    start = threading.Barrier(len(postings) + 1)

    def build(i: int) -> None:
        start.wait()
        results[i] = pt.posting_terms(st._scrub_listing_plumbing(postings[i]))

    def other_encoder_traffic() -> None:
        start.wait()
        for i in range(20):
            engine.encode([f"Unrelated piece {i} about forklifts."], dim=768, task_type=TASK_CLASSIFICATION)

    threads = [threading.Thread(target=build, args=(i,)) for i in range(len(postings))]
    threads.append(threading.Thread(target=other_encoder_traffic))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(results[i] is not None for i in range(len(postings))), results


def test_a_build_encodes_the_posting_once(engine, deployed_dir, monkeypatch):
    """The order a resume build runs: the posting filter, the JD tool pick on
    the filtered text (build_structured_prompt), then on title lines + the
    raw text (listing.py). Each used to cost its own encoder pass."""
    if not LAB_ARTIFACT.is_file():
        pytest.skip("lab tagger artifact not present")
    shutil.copy(LAB_ARTIFACT, deployed_dir / pt.ARTIFACT_NAME)
    description = POSTING.split("Description:\n", 1)[1]

    calls: list[tuple[str, list[str]]] = []
    real_backend, real_tokens = engine._backend_encode, engine.encode_with_tokens
    monkeypatch.setattr(engine, "_backend_encode",
                        lambda texts, *a, **k: calls.append(("pooled", list(texts))) or real_backend(texts, *a, **k))
    monkeypatch.setattr(engine, "encode_with_tokens",
                        lambda texts, *a, **k: calls.append(("tokens", list(texts))) or real_tokens(texts, *a, **k))
    engine._embedding_cache.clear()

    filtered = st.strip_listing_plumbing(description)
    first = st._extract_jd_tools(filtered, ())
    second = st._extract_jd_tools(f"Platform Engineer\nPlatform Engineer\n{description}", ())

    assert [kind for kind, _ in calls] == ["tokens", "tokens"], calls
    # The second pass is only the title line no earlier shape had.
    assert calls[1][1] == ["Platform Engineer"]
    assert any("terraform" in t.lower() for t in first)
    assert {t.lower() for t in first} <= {t.lower() for t in second} | {"platform engineer"}
