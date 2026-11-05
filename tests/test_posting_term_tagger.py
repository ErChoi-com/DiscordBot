"""The term tagger's labels must survive nomic's tokenizer both ways.

Training turns each Opus term (a character span) into per-token BIO tags
under the "classification: " prefix; inference turns tags back into terms.
If either side is off by the prefix or splits a word, the tagger trains on
the wrong tokens and nothing downstream would notice.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def tagger():
    transformers = pytest.importorskip("transformers")
    import posting_term_tagger as ptt
    from services.semantic.engine import task_prefix
    from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION, TASK_CLASSIFICATION

    try:
        tok = transformers.AutoTokenizer.from_pretrained(HF_MODEL_ID, revision=HF_MODEL_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("nomic tokenizer not in the local HF cache")
    return ptt, tok, task_prefix(TASK_CLASSIFICATION)


def _terms(text: str, spans: list[tuple[str, str]]) -> list[dict]:
    return [{"type": kind, "text": term, "start": text.index(term)} for kind, term in spans]


@pytest.mark.parametrize("text, spans", [
    ("Experience with SolidWorks and GD&T per ASME Y14.5 is required.",
     [("TOOL", "SolidWorks"), ("METHOD", "GD&T"), ("STANDARD", "ASME Y14.5")]),
    ("Write C++ and Python services on AWS; hold a valid G2 licence.",
     [("TOOL", "C++"), ("TOOL", "Python"), ("TOOL", "AWS"), ("CREDENTIAL", "G2 licence")]),
    ("Use an oscilloscope to debug PCB designs.", [("TOOL", "oscilloscope")]),
])
def test_gold_tags_decode_back_to_the_same_terms(tagger, text, spans):
    ptt, tok, prefix = tagger
    enc = ptt.Encoded(tok, text, _terms(text, spans), prefix)
    tags = [0 if t == ptt.IGNORE else t for t in enc.labels]
    assert ptt.decode(enc, tags, text) == spans


def test_prefix_tokens_carry_no_label(tagger):
    ptt, tok, prefix = tagger
    text = "Python"
    enc = ptt.Encoded(tok, text, _terms(text, [("TOOL", "Python")]), prefix)
    labelled = [i for i, t in enumerate(enc.labels) if t not in (ptt.IGNORE, 0)]
    assert [text[enc.offsets[i][0]:enc.offsets[i][1]].lower() for i in labelled] == ["python"]


def test_a_tag_on_only_the_first_word_piece_still_yields_the_whole_word(tagger):
    ptt, tok, prefix = tagger
    text = "Model parts in SolidWorks daily."
    enc = ptt.Encoded(tok, text, [], prefix)
    first = next(i for i, off in enumerate(enc.offsets) if off and off[0] == text.index("SolidWorks"))
    tags = [0] * len(enc.labels)
    tags[first] = ptt.TAGS.index("B-TOOL")
    assert ptt.decode(enc, tags, text) == [("TOOL", "SolidWorks")]


def test_a_junk_piece_has_no_terms(tagger):
    ptt, tok, prefix = tagger
    text = "#Coop, #Internship, #LI-EN1"
    enc = ptt.Encoded(tok, text, [], prefix)
    assert all(t in (0, ptt.IGNORE) for t in enc.labels)
    assert ptt.decode(enc, [0] * len(enc.labels), text) == []
