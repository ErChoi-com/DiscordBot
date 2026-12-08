"""The posting term tagger: the skill terms a posting asks for, read off nomic's token states.

structured._extract_jd_tools used to find these with curated lists plus a
guess from spelling. On 304 postings from employers held out of training,
scored against Opus term labels (scripts/posting_term_tagger.py), that found
31% of the terms at 60% precision; this tagger finds 73% at the same
precision, and tags a term in 1.1% of junk pieces.

A typed BIO tag per token (TOOL, STANDARD, METHOD, CREDENTIAL) comes from a
small BiGRU over nomic-embed-text-v1.5's last hidden states for
"classification: " + piece. Those states fall out of the same forward pass
that produces the pooled vectors the boilerplate head reads
(SemanticEngine.encode_with_tokens), so tagging costs the GRU and nothing
more on the encoder.

The artifact is a plain dict (loads with weights_only=True) holding the head
state and the encoder it was trained on; a head trained on one encoder means
nothing on another, so a mismatch refuses to load and the caller keeps the
rules.
"""
from __future__ import annotations

import collections
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

FORMAT = "posting_term_tagger/1"
ARTIFACT_NAME = "posting_term_tagger.pt"
TYPES = ("TOOL", "STANDARD", "METHOD", "CREDENTIAL")
TAGS = ("O",) + tuple(f"{p}-{t}" for t in TYPES for p in ("B", "I"))
DIM = 768
HIDDEN = 192
# Training truncated pieces here. Serving does not: the GRU reads any length,
# and tagging the tail of a long piece beats dropping it.
MAX_LEN = 256
IGNORE = -100


def encoder_identity() -> dict:
    """What produced the token states; saved with the head and checked on load."""
    from services.semantic.engine import task_prefix
    from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION, TASK_CLASSIFICATION

    return {"model": HF_MODEL_ID, "revision": HF_MODEL_REVISION, "prefix": task_prefix(TASK_CLASSIFICATION)}


class Encoded:
    """Tokens, token labels and word ids for one text, with the prefix accounted for.

    `terms` ([{type, text, start}]) gives training labels; serving passes [].
    `max_len` None tokenizes the whole text.
    """

    def __init__(self, tokenizer, text: str, terms: list[dict], prefix: str, max_len: int | None = MAX_LEN) -> None:
        enc = tokenizer(prefix + text, truncation=max_len is not None, max_length=max_len, return_offsets_mapping=True)
        self.input_ids = enc["input_ids"]
        self.word_ids = enc.word_ids()
        shift = len(prefix)
        self.offsets = [(max(0, s - shift), max(0, e - shift)) if e > shift else None for s, e in enc["offset_mapping"]]
        labels = [IGNORE if off is None or off[0] == off[1] else 0 for off in self.offsets]
        for term in terms:
            start, end = term["start"], term["start"] + len(term["text"])
            first = True
            for i, off in enumerate(self.offsets):
                if off is None or off[0] == off[1] or off[1] <= start or off[0] >= end:
                    continue
                labels[i] = TAGS.index(("B-" if first else "I-") + term["type"])
                first = False
        self.labels = labels


def spans(enc: Encoded, tags: list[int], text: str, probs: list[float] | None = None) -> list[tuple[str, str, float]]:
    """(type, term, confidence) per tagged span, widened to whole words.

    Confidence is the mean probability of the tags that made the span; 1.0
    when no probabilities are given.
    """
    found: list[list] = []  # [kinds, start, end, word id, last token, tag probabilities]
    for i, tag in enumerate(tags):
        off = enc.offsets[i]
        if off is None or off[0] == off[1]:
            continue
        name = TAGS[tag]
        if name == "O":
            continue
        kind = name[2:]
        p = 1.0 if probs is None else probs[i]
        prev = found[-1] if found and found[-1][4] == i - 1 else None
        # An I- tag, or any tag on the next piece of the same word, extends the
        # span it directly follows; a stray I- with nothing to extend opens one.
        # So does a tag on a token touching the span with no space between:
        # BERT splits "GD&T" into three words, and the tagger can type them
        # differently ("GD" STANDARD, "&" METHOD, "T" TOOL) while all three
        # are the one term.
        same_kind = prev is not None and max(prev[0], key=prev[0].get) == kind
        if prev is not None and (
            (same_kind and (name.startswith("I-") or enc.word_ids[i] == prev[3])) or off[0] == prev[2]
        ):
            prev[2], prev[3], prev[4] = off[1], enc.word_ids[i], i
            prev[0][kind] = prev[0].get(kind, 0.0) + p
            prev[5].append(p)
        else:
            # A span opened on a later piece of a word ("Qu", "##alcomm" with
            # only the second tagged) starts at the word's first piece, or the
            # Skills line gets "alcomm" (Qualcomm posting, 2026-11-05).
            start = off[0]
            k = i - 1
            while k >= 0 and enc.offsets[k] and enc.word_ids[i] is not None and enc.word_ids[k] == enc.word_ids[i]:
                start = enc.offsets[k][0]
                k -= 1
            found.append([{kind: p}, start, off[1], enc.word_ids[i], i, [p]])
    out = []
    for kinds, start, end, word, last, ps in found:
        # The type that carried the most probability across the span's tags.
        kind = max(kinds, key=kinds.get)
        # A word split into pieces ("Solid", "##Works") is taken whole.
        j = last + 1
        while j < len(enc.offsets) and enc.offsets[j] and enc.word_ids[j] == word:
            end = enc.offsets[j][1]
            j += 1
        term = text[start:end].strip()
        if term:
            out.append((kind, term, sum(ps) / len(ps)))
    return out


def decode(enc: Encoded, tags: list[int], text: str) -> list[tuple[str, str]]:
    """(type, term) spans from per-token tags, widened to whole words."""
    return [(kind, term) for kind, term, _ in spans(enc, tags, text)]


class TermHead(nn.Module):
    """BiGRU + linear over frozen token states; dropout only matters in training."""

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.gru = nn.GRU(DIM, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(2 * hidden, len(TAGS))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.drop(states))
        return self.out(self.drop(h))


def save_term_tagger(path: Path, state: dict, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": FORMAT,
        "tags": list(TAGS),
        "encoder": encoder_identity(),
        "hidden": HIDDEN,
        "max_len": MAX_LEN,
        "state": {k: v.detach().cpu().float().clone() for k, v in state.items()},
        "metrics": metrics,
    }, path)


def load_term_tagger(path: Path) -> TermHead:
    """Load and check an artifact; raises ValueError when it does not fit this encoder."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError(f"unknown format {data.get('format')!r}")
    if tuple(data.get("tags") or ()) != TAGS:
        raise ValueError(f"tags {data.get('tags')} != {list(TAGS)}")
    if data.get("encoder") != encoder_identity():
        raise ValueError(f"trained on encoder {data.get('encoder')}, running {encoder_identity()}")
    if data.get("hidden") != HIDDEN or data.get("max_len") != MAX_LEN:
        raise ValueError(f"hidden/max_len {data.get('hidden')}/{data.get('max_len')} != {HIDDEN}/{MAX_LEN}")
    head = TermHead()
    head.load_state_dict(data["state"])
    return head.eval()


@lru_cache(maxsize=1)
def deployed_term_tagger() -> TermHead | None:
    """The tagger deployed next to the posting model, else None (the rules decide).

    Looked up in posting_classifier._model_dir() as ARTIFACT_NAME. The result,
    failure included, is cached: a bad artifact costs one load attempt, not
    one per posting.
    """
    from services.resumes.posting_classifier import _model_dir

    path = _model_dir() / ARTIFACT_NAME
    if not path.is_file():
        return None
    try:
        head = load_term_tagger(path)
    except Exception as exc:
        print(f"Posting term tagger not loaded ({exc}); using the rules picker")
        return None
    print(f"Posting terms: tagger {path}")
    return head


class JDTerm(str):
    """A term as plain text that also remembers what the tagger called it.

    A str so every existing consumer of the JD tool list (slicing, joining,
    lower(), prompt formatting) takes it unchanged; only the Skills gate reads
    `kind` and `confidence`.
    """

    kind: str
    confidence: float

    # Defaults only so pickles written before __getnewargs__ existed (text alone)
    # still load; their kind and confidence come back from the instance dict.
    def __new__(cls, text: str, kind: str = "", confidence: float = 0.0) -> JDTerm:
        obj = super().__new__(cls, text)
        obj.kind = kind
        obj.confidence = confidence
        return obj

    # str's own __getnewargs__ hands pickle only the text, which __new__ refuses;
    # resume_trials pickles the render inputs (JD tool list included) per build.
    def __getnewargs__(self) -> tuple[str, str, float]:  # type: ignore[override]  # str's takes the text alone
        return str(self), self.kind, self.confidence


@dataclass(frozen=True)
class PostingTerm:
    text: str  # first surface form seen
    kind: str
    pieces: int  # how many kept pieces name it
    confidence: float  # mean span confidence across those pieces
    first: int  # piece index of the first mention


def tag_pieces(head: TermHead, tokenizer, pieces: list[str], token_rows: list[tuple[list[int], torch.Tensor]],
               prefix: str) -> list[list[tuple[str, str, float]]]:
    """(type, term, confidence) spans per piece from its nomic token states.

    `token_rows` is (input_ids, states) per piece as the encoder produced them;
    the tokenizer is re-run only for offsets and word ids, and must agree.
    """
    out = []
    with torch.inference_mode():
        for piece, (ids, states) in zip(pieces, token_rows):
            enc = Encoded(tokenizer, piece, [], prefix, max_len=None)
            n = min(len(ids), len(enc.input_ids))
            if list(ids[:n]) != list(enc.input_ids[:n]):
                raise ValueError("tokenizer and encoder disagree on a piece's tokens")
            if n < len(enc.input_ids):  # the encoder truncated; drop what it never saw
                enc.input_ids, enc.word_ids, enc.offsets = enc.input_ids[:n], enc.word_ids[:n], enc.offsets[:n]
            probs = torch.softmax(head(states[:n].float().unsqueeze(0))[0], -1)
            best = probs.argmax(-1)
            out.append(spans(enc, best.tolist(), piece, probs.max(-1).values.tolist()))
    return out


def aggregate(per_piece: list[list[tuple[str, str, float]]]) -> list[PostingTerm]:
    """One entry per term (case-insensitive) for a whole posting, strongest first.

    Ordered by type (TOOL, STANDARD, METHOD, CREDENTIAL), then by how many
    pieces name the term, then by confidence: callers cap these lists, and a
    term the posting repeats is the one it most wants.
    """
    seen: dict[str, dict] = {}
    for index, found in enumerate(per_piece):
        for kind, term, conf in found:
            key = " ".join(term.lower().split())
            entry = seen.setdefault(key, {"text": term, "kinds": collections.Counter(), "confs": [], "first": index,
                                          "pieces": set()})
            entry["kinds"][kind] += 1
            entry["confs"].append(conf)
            entry["pieces"].add(index)
    terms = [
        PostingTerm(e["text"], e["kinds"].most_common(1)[0][0], len(e["pieces"]),
                    sum(e["confs"]) / len(e["confs"]), e["first"])
        for e in seen.values()
    ]
    return sorted(terms, key=lambda t: (TYPES.index(t.kind), -t.pieces, -t.confidence, t.first))


_MEMO: collections.OrderedDict[str, tuple[PostingTerm, ...]] = collections.OrderedDict()
_MEMO_LOCK = threading.Lock()
_MEMO_SIZE = 16
# Spans per piece, whatever the mask says of it. One build hands the tagger
# the same posting in several shapes (filtered, with the title lines on top,
# a highlights line alone); keyed by piece, each shape only encodes the
# pieces no earlier one had.
_PIECE_SPANS: collections.OrderedDict[str, list[tuple[str, str, float]]] = collections.OrderedDict()
_PIECE_SPANS_SIZE = 1024


def posting_terms(text: str) -> tuple[PostingTerm, ...] | None:
    """Terms the tagger finds in the pieces of `text` the boilerplate head keeps.

    None when the tagger or the encoder cannot run here; the caller keeps its
    rules. `text` should already be scrubbed of scrape plumbing (URLs, ATS
    footers): this splits and masks it the way retain_resume_relevant_text
    does, so the pieces and verdicts are the ones the rest of the build sees.
    A resume build asks several times per posting, so results are memoised,
    whole and per piece.
    """
    text = str(text or "").strip()
    head = deployed_term_tagger()
    if head is None or not text:
        return None if head is None else ()
    with _MEMO_LOCK:
        if text in _MEMO:
            _MEMO.move_to_end(text)
            return _MEMO[text]
    result = _posting_terms_uncached(head, text)
    if result is not None:
        with _MEMO_LOCK:
            _MEMO[text] = result
            while len(_MEMO) > _MEMO_SIZE:
                _MEMO.popitem(last=False)
    return result


def _posting_terms_uncached(head: TermHead, text: str) -> tuple[PostingTerm, ...] | None:
    from services.resumes import posting_classifier as pc
    from services.resumes.posting_segments import split_description
    from services.semantic.engine import get_semantic_engine, task_prefix
    from services.semantic.prompts import TASK_CLASSIFICATION

    pieces = split_description(text)
    if not pieces:
        return ()
    stripped = [p.strip() for p in pieces]
    with _MEMO_LOCK:
        known = {p: _PIECE_SPANS[p] for p in stripped if p in _PIECE_SPANS}
    missing = list(dict.fromkeys(p for p in stripped if p not in known))
    try:
        engine = get_semantic_engine()
        if missing:
            # One pass over what no earlier call tagged: its pooled vectors land
            # in the engine's cache, so the mask below reads them back instead
            # of encoding the posting again.
            encoded = engine.encode_with_tokens(missing, dim=pc.NOMIC_DIM, task_type=TASK_CLASSIFICATION)
            if encoded is None:
                return None
            # The fast tokenizer cannot be entered from two threads at once
            # ("RuntimeError: Already borrowed"); every other use of it runs
            # under the engine's inference lock, so this does too. Two
            # concurrent builds in the trial harness lost the tagger on 15 of
            # 30 postings without it.
            model = engine._model
            if model is None:
                return None
            with engine._inference_lock:
                found = tag_pieces(head, model.tokenizer, missing, encoded[1],
                                   task_prefix(TASK_CLASSIFICATION))
            known.update(zip(missing, found))
            with _MEMO_LOCK:
                for piece, spans_ in zip(missing, found):
                    _PIECE_SPANS[piece] = spans_
                    _PIECE_SPANS.move_to_end(piece)
                while len(_PIECE_SPANS) > _PIECE_SPANS_SIZE:
                    _PIECE_SPANS.popitem(last=False)
        mask = pc._nomic_boilerplate_mask(pieces, pc.active_thresholds()[0], None) or [True] * len(pieces)
    except Exception as exc:
        print(f"Posting term tagger failed ({type(exc).__name__}: {exc}); using the rules picker")
        return None
    per_piece = [known[piece] if keep else [] for piece, keep in zip(stripped, mask)]
    return tuple(aggregate(per_piece))
