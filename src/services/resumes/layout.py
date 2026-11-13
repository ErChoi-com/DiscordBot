"""Font-exact layout model for structured resume pages.

Where a bullet wraps, and so how much page it takes, is decided by three things
TeX knows before anything is typeset: the width of every glyph in the fonts the
template selects (with kerns and ligatures), the interword glue those fonts
define, and the line-breaking rule (Knuth-Plass). This module asks TeX for the
first two once, then does the third itself:

* ``measure_layout`` compiles ONE probe document built from the document's own
  preamble and sections. Inside a real bullet of each list convention TeX
  reports its glyph widths, kern/ligature adjustments, space factors, glue,
  line width and breaking parameters; vboxes of the real sections report the
  vertical pitch of an item, of a wrapped line, and of every entry. The numbers
  come back in the PDF's Info dictionary. Cached by the probe's hash.
* ``LayoutMetrics.lines`` reruns TeX's line breaker on a bullet's LaTeX.
* ``LayoutMetrics.height`` sums a document's entries and items, so two
  documents' difference in page fill is predicted without compiling either.
* ``autofit`` marks bullets whose last line TeX can pull back by tightening
  interword spaces within the font's own shrink (``\\looseness=-1``, no
  hyphenation), which is how a page keeps a bullet it would otherwise shed.

Everything here is a prediction; callers confirm with a compile.
"""

from __future__ import annotations

import hashlib
import io
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

LAYOUT_INFO_KEY = "/JobbotLayout"
#: Bumped whenever the probe's output format changes, so cached metrics from
#: an older probe are not parsed with the new reader.
PROBE_VERSION = "2"
#: Prepended to a bullet by autofit. \looseness=-1 asks TeX for the best
#: breaking with one line fewer; \hyphenpenalty=10000 keeps it from getting
#: there by hyphenating a word (an ATS reads "micro-" and "controller").
AUTOFIT_PREFIX = "\\looseness=-1\\relax\\hyphenpenalty=10000\\relax "
#: Amounts (sp) a wholly typeset document is squeezed by to read its vertical
#: shrink off TeX's badness: 1pt to 128pt.
SHRINK_LADDER = tuple(65536 << k for k in range(8))

_SECTION_LINE = re.compile(r"^[ \t]*\\section\*?\{")
_CATS_LINE = re.compile(r"^% \[[^\]\n]*\]\s*$")
# The renderer writes every item as two spaces and the item command, then
# either " text" (env style) or "{text}" (braced style).
_ITEM_LINE = re.compile(r"^  (\\[A-Za-z]+)(?=[ {])")
_WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Document structure (what render_structured_resume emits)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Convention:
    list_begin: str
    list_end: str
    item_command: str
    braced: bool

    def item(self, text: str) -> str:
        if self.braced:
            return f"  {self.item_command}{{{text}}}"
        return f"  {self.item_command} {text}"

    @property
    def key(self) -> tuple[str, str, str, bool]:
        return (self.list_begin, self.list_end, self.item_command, self.braced)


@dataclass(slots=True)
class Entry:
    key: str  # categories line + header, whitespace-normalised
    chunk: int  # index into ParsedDocument.chunks
    start: int  # first line (the \smallskip or categories line)
    list_begin: int  # line index of the list opener
    end: int  # one past the list closer
    items: list[tuple[int, str]]  # (line index, item text)
    convention: Convention


@dataclass(slots=True)
class ParsedDocument:
    lines: list[str]
    preamble_end: int  # line index of \begin{document}
    chunks: list[tuple[int, int]]  # [start, end) line spans, one per \section
    entries: list[Entry]

    def chunk_text(self, index: int, replace: dict[int, list[str]] | None = None) -> str:
        """The chunk's lines, with entry spans swapped per ``replace``
        (entry index -> replacement lines)."""
        start, end = self.chunks[index]
        replace = replace or {}
        spans = {
            self.entries[i].start: (self.entries[i].end, lines)
            for i, lines in replace.items()
        }
        out: list[str] = []
        line = start
        while line < end:
            if line in spans:
                stop, lines = spans[line]
                out.extend(lines)
                line = stop
                continue
            out.append(self.lines[line])
            line += 1
        return "\n".join(out)


def _strip_autofit(text: str) -> tuple[str, bool]:
    if text.startswith(AUTOFIT_PREFIX):
        return text[len(AUTOFIT_PREFIX):], True
    return text, False


def parse_document(document: str) -> ParsedDocument | None:
    """Split a rendered structured document into sections and entries.

    Entries are found by the renderer's own ``% [categories]`` line, then the
    verbatim header, the list opener, one line per item, and the list closer.
    Anything else in a section (skills, education lines) is static text.
    """
    lines = document.split("\n")
    try:
        begin = next(i for i, line in enumerate(lines) if "\\begin{document}" in line)
        finish = next(i for i in range(len(lines) - 1, -1, -1) if "\\end{document}" in lines[i])
    except StopIteration:
        return None
    sections = [i for i in range(begin + 1, finish) if _SECTION_LINE.match(lines[i])]
    if not sections:
        return None
    chunks = [(s, sections[k + 1] if k + 1 < len(sections) else finish) for k, s in enumerate(sections)]
    entries: list[Entry] = []
    seen: dict[str, int] = {}
    for chunk_index, (start, end) in enumerate(chunks):
        line = start
        while line < end:
            if not _CATS_LINE.match(lines[line]):
                line += 1
                continue
            cats = line
            probe = cats + 1
            while probe < end and not _ITEM_LINE.match(lines[probe]) and not _CATS_LINE.match(lines[probe]):
                probe += 1
            item = _ITEM_LINE.match(lines[probe]) if probe < end else None
            if item is None or _CATS_LINE.match(lines[probe]) or probe - 1 <= cats:
                line = probe  # an entry with no items: nothing a refit moves
                continue
            opener = probe - 1
            command = item.group(1)
            items: list[tuple[int, str]] = []
            braced = lines[probe][2 + len(command):].startswith("{")
            while probe < end:
                match = _ITEM_LINE.match(lines[probe])
                if not match or match.group(1) != command:
                    break
                rest = lines[probe][2 + len(command):]
                text = rest[1:-1] if braced and rest.endswith("}") else rest.lstrip(" ")
                items.append((probe, text))
                probe += 1
            if probe >= end:
                return None  # a list with no closer inside its section
            smallskip = cats > start and lines[cats - 1].strip() == "\\smallskip"
            header = " ".join(lines[cats + 1:opener])
            key = _WS.sub(" ", f"{lines[cats].strip()}|{header}").strip()
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 1:
                key = f"{key}#{seen[key]}"
            entries.append(
                Entry(
                    key=key,
                    chunk=chunk_index,
                    start=cats - 1 if smallskip else cats,
                    list_begin=opener,
                    end=probe + 1,
                    items=items,
                    convention=Convention(lines[opener], lines[probe], command, braced),
                )
            )
            line = probe + 1
    if not entries:
        return None
    return ParsedDocument(lines=lines, preamble_end=begin, chunks=chunks, entries=entries)


# ---------------------------------------------------------------------------
# Probe document
# ---------------------------------------------------------------------------

# Everything the probe typesets is inside \vbox and \hbox registers that are
# never shipped; results accumulate in \jb@out and leave through \pdfinfo.
_PROBE_MACROS = r"""\makeatletter
\newbox\jb@box \newcount\jb@a \newcount\jb@b \newcount\jb@fid \newdimen\jb@d \newdimen\jb@n
\vbadness=10000 \vfuzz=\maxdimen
\gdef\jb@out{}
\def\jb@add#1{\xdef\jb@out{\jb@out#1}}
\def\jb@w{\ifnum\jb@a<127 \jb@add{ \number\fontcharwd\font\jb@a}\advance\jb@a\@ne
  \ifnum\jb@a=23 \jb@a=33 \fi\expandafter\jb@w\fi}
\def\jb@pa{\ifnum\jb@a<127 \jb@b=33 \jb@pb\advance\jb@a\@ne\expandafter\jb@pa\fi}
\def\jb@pb{\ifnum\jb@b<127 \setbox\jb@box\hbox{\char\jb@a\char\jb@b}%
  \jb@d=\dimexpr\wd\jb@box-\fontcharwd\font\jb@a-\fontcharwd\font\jb@b\relax
  \ifdim\jb@d=\z@\else\jb@add{ \number\jb@a.\number\jb@b.\number\jb@d}\fi
  \advance\jb@b\@ne\expandafter\jb@pb\fi}
\def\jb@s{\ifnum\jb@a<127 \jb@add{ \number\sfcode\jb@a}\advance\jb@a\@ne\expandafter\jb@s\fi}
\def\jb@font#1{%
  \expandafter\ifx\csname jb@f@\fontname\font\endcsname\relax
    \global\advance\jb@fid\@ne
    \expandafter\xdef\csname jb@f@\fontname\font\endcsname{\number\jb@fid}%
    \jb@add{ |F\number\jb@fid\space\number\fontdimen2\font\space\number\fontdimen3\font
      \space\number\fontdimen4\font\space\number\fontdimen7\font\space\number\fontdimen6\font
      \space |W}\jb@a=21 \jb@w\jb@add{ |K}\jb@a=33 \jb@pa
  \fi
  \jb@add{ |U#1 \csname jb@f@\fontname\font\endcsname}}
\def\jb@measure#1{%
  \jb@add{ |C#1 \number\linewidth\space\number\baselineskip\space\number\rightskip
    \space\number\gluestretch\rightskip\space\number\gluestretchorder\rightskip
    \space\number\glueshrink\rightskip\space\number\glueshrinkorder\rightskip
    \space\number\leftskip\space\number\spaceskip\space\number\xspaceskip
    \space\number\linepenalty\space\number\pretolerance\space\number\tolerance
    \space\number\hyphenpenalty\space\number\exhyphenpenalty
    \space\number\doublehyphendemerits\space\number\finalhyphendemerits
    \space\number\adjdemerits\space |S}\jb@a=33 \jb@s
  \jb@font{r}{\bfseries\jb@font{b}}{\itshape\jb@font{i}}}
\def\jb@h#1{\jb@add{ |H#1 \number\dimexpr\ht\jb@box+\dp\jb@box\relax}}
"""


def _brace_depth(text: str) -> tuple[int, int]:
    """(unmatched closers, unmatched openers) outside comments and escapes."""
    depth = lowest = 0
    for line in text.split("\n"):
        line = re.sub(r"(?<!\\)%.*", "", line)
        line = line.replace("\\\\", "").replace("\\{", "").replace("\\}", "")
        for char in line:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                lowest = min(lowest, depth)
    return -lowest, depth - lowest


def _vbox(tag: str, body: str, squeeze: int | None = None) -> str:
    """Typeset ``body`` into \\jb@box and report its height as ``tag``. With
    ``squeeze``, set it that many sp shorter than the natural height saved in
    \\jb@n and report the badness instead (1000000 when it cannot shrink so far)."""
    from .resume import _close_small_itemize_group_brace, _normalize_unclosed_resume_lists

    # The compile sanitizer sees this body inside the vbox's braces, where it
    # escapes a full-line comment's % into visible text (text before \item:
    # "missing \item"), so comments go. It also closes a "{\small" list group
    # left open, as it does for the real document; closing it first keeps the
    # balancing below from adding a second brace for the same group.
    body = "\n".join(line for line in body.split("\n") if not line.lstrip().startswith("%"))
    body = _close_small_itemize_group_brace(body)
    # A \resumeSubheading outside any list gets one opened for it, closed at
    # the next \section: past this box, where it would swallow the box's brace.
    # The sentinel section closes it inside.
    body = _normalize_unclosed_resume_lists(body + "\n\\section{}").rsplit("\n", 1)[0]
    # Any group still unbalanced would swallow the vbox's own closing brace.
    closers, openers = _brace_depth(body)
    to = f" to\\dimexpr\\jb@n-{squeeze}sp\\relax" if squeeze is not None else ""
    report = f"\\jb@add{{ |B{tag} \\number\\badness}}" if squeeze is not None else f"\\jb@h{{{tag}}}"
    return (
        f"\\setbox\\jb@box\\vbox{to}{{\\hsize\\textwidth\\linewidth\\textwidth"
        "\\columnwidth\\textwidth\\@totalleftmargin\\z@\n"
        f"{'{' * closers}{body}\n{'}' * openers}\\par}}{report}\n"
    )


@dataclass(slots=True)
class _ProbePlan:
    document: str
    entry_tags: dict[str, tuple[str, str]]  # entry key -> (with-one-item tag, without tag)
    convention_tags: dict[tuple, tuple[str, str, str, str]]  # key -> (measure id, one, two, wrapped)
    whole_tags: list[str]  # per wholly typeset document, in order


def _body(doc: ParsedDocument) -> str:
    finish = max(i for i, line in enumerate(doc.lines) if "\\end{document}" in line)
    return "\n".join(doc.lines[doc.preamble_end + 1 : finish])


def build_probe(docs: list[ParsedDocument], whole: int = 1) -> _ProbePlan:
    """One probe covering every entry and list convention in ``docs``.

    Entry pitch = height of its section with the entry cut to one one-line item,
    minus the section without it: what the entry itself costs, header, list
    chrome and the glue around it included. Item and wrapped-line pitch come
    from the same section with that entry holding two items, or one item
    broken over two lines.

    The first ``whole`` documents are also typeset entire, for their natural
    height: what the page would hold if it never broke and no glue shrank.
    That anchors ``LayoutMetrics.natural_height``; a compiled page cannot,
    since a full page shrinks its glue and an overfull one breaks early.
    """
    first = docs[0]
    preamble = "\n".join(first.lines[: first.preamble_end + 1])
    parts = [preamble, _PROBE_MACROS]
    entry_tags: dict[str, tuple[str, str]] = {}
    convention_tags: dict[tuple, tuple[str, str, str, str]] = {}
    counter = 0
    whole_tags = [f"w{index}" for index in range(min(whole, len(docs)))]
    for index, name in enumerate(whole_tags):
        body = _body(docs[index])
        parts.append(_vbox(name, body))
        parts.append("\\jb@n=\\ht\\jb@box")
        # How far the page's glue shrinks: badness 100*(x/shrink)^3 of the
        # body squeezed x short, over a ladder of x (see _shrink_from).
        for squeeze in SHRINK_LADDER:
            parts.append(_vbox(f"{name}.{squeeze}", body, squeeze))

    def tag() -> str:
        nonlocal counter
        counter += 1
        return f"v{counter}"

    for doc in docs:
        for index, entry in enumerate(doc.entries):
            conv = entry.convention
            head = doc.lines[entry.start : entry.list_begin + 1]
            closer = [conv.list_end]
            if entry.key not in entry_tags:
                one, without = tag(), tag()
                entry_tags[entry.key] = (one, without)
                parts.append(_vbox(one, doc.chunk_text(entry.chunk, {index: [*head, conv.item("x"), *closer]})))
                # A section's only entry takes the section with it: the renderer
                # skips an empty section, and an empty list is a LaTeX error.
                alone = sum(e.chunk == entry.chunk for e in doc.entries) == 1
                parts.append(_vbox(without, "" if alone else doc.chunk_text(entry.chunk, {index: []})))
            if conv.key not in convention_tags:
                ids = (f"c{len(convention_tags)}", tag(), tag(), tag())
                convention_tags[conv.key] = ids
                measure = conv.item(f"\\jb@measure{{{ids[0]}}}x")
                parts.append(_vbox("m" + ids[0], doc.chunk_text(entry.chunk, {index: [*head, measure, *closer]})))
                parts.append(_vbox(ids[1], doc.chunk_text(entry.chunk, {index: [*head, conv.item("x"), *closer]})))
                parts.append(_vbox(ids[2], doc.chunk_text(entry.chunk, {index: [*head, conv.item("x"), conv.item("x"), *closer]})))
                parts.append(_vbox(ids[3], doc.chunk_text(entry.chunk, {index: [*head, conv.item("x\\newline x"), *closer]})))
    parts.append(
        "\\jb@add{ |P \\number\\paperheight}\n"
        "\\jb@add{ |T \\number\\dimexpr1in+\\voffset+\\topmargin+\\headheight+\\headsep\\relax"
        "\\space\\number\\textheight\\space\\number\\topskip}\n"
        "\\ifdefined\\pdfinfo\\pdfinfo{" + LAYOUT_INFO_KEY + " (\\jb@out)}\\else"
        "\\special{pdf:docinfo<<" + LAYOUT_INFO_KEY + " (\\jb@out)>>}\\fi\n"
        "\\makeatother\nx\n\\end{document}\n"
    )
    return _ProbePlan("\n".join(parts), entry_tags, convention_tags, whole_tags)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FontMetrics:
    space: int
    stretch: int
    shrink: int
    extra: int
    quad: int
    widths: dict[int, int]
    pairs: dict[tuple[int, int], int]

    def width(self, code: int) -> int:
        found = self.widths.get(code)
        return found if found else self.widths.get(111, self.quad // 2)  # 'o'


@dataclass(slots=True)
class ConventionMetrics:
    linewidth: int
    baselineskip: int
    rightskip: tuple[int, int, int, int, int]  # natural, stretch, order, shrink, order
    leftskip: int
    spaceskip: int
    xspaceskip: int
    linepenalty: int
    pretolerance: int
    tolerance: int
    hyphenpenalty: int
    exhyphenpenalty: int
    doublehyphendemerits: int
    finalhyphendemerits: int
    adjdemerits: int
    sfcodes: dict[int, int]
    fonts: dict[str, FontMetrics]  # "r", "b", "i"
    item_pitch: int = 0
    line_pitch: int = 0


@dataclass(slots=True)
class LayoutMetrics:
    paper_height: int
    conventions: dict[tuple, ConventionMetrics]
    entry_pitch: dict[str, int]
    text_top: int = 0  # paper top to text area top
    text_height: int = 0
    topskip: int = 0
    whole: list[int] = field(default_factory=list)  # natural height per wholly typeset document
    shrink: list[int] = field(default_factory=list)  # vertical shrink per wholly typeset document
    #: (entry-model height, natural height, shrink) of the wholly typeset
    #: documents, filled in by measure_layout once the documents are parsed.
    anchors: list[tuple[int, int, int]] = field(default_factory=list)
    _line_cache: dict = field(default_factory=dict)

    def convention(self, conv: Convention) -> ConventionMetrics | None:
        return self.conventions.get(conv.key)

    def lines(self, text: str, conv: Convention) -> int | None:
        """Lines TeX breaks this bullet's LaTeX into."""
        found = self._breaks(text, conv)
        return found[0] if found else None

    def min_lines(self, text: str, conv: Convention) -> int | None:
        """Fewest lines reachable by shrinking interword glue within its limit."""
        found = self._breaks(text, conv)
        return found[1] if found else None

    def last_line_fraction(self, text: str, conv: Convention) -> float | None:
        found = self._breaks(text, conv)
        return found[2] if found else None

    def _breaks(self, text: str, conv: Convention):
        key = (conv.key, text)
        if key in self._line_cache:
            return self._line_cache[key]
        metrics = self.conventions.get(conv.key)
        result = None
        if metrics is not None:
            elements = _elements(_strip_autofit(text)[0], metrics)
            result = _break_paragraph(elements, metrics)
        self._line_cache[key] = result
        return result

    def item_height(self, text: str, conv: Convention) -> int | None:
        metrics = self.conventions.get(conv.key)
        body, fitted = _strip_autofit(text)
        found = self._breaks(body, conv)
        if metrics is None or found is None:
            return None
        lines, fewest, _ = found
        if fitted and fewest < lines:
            lines -= 1
        return metrics.item_pitch + (lines - 1) * metrics.line_pitch

    def entry_height(self, doc: ParsedDocument, entry: Entry) -> int | None:
        pitch = self.entry_pitch.get(entry.key)
        metrics = self.conventions.get(entry.convention.key)
        if pitch is None or metrics is None or not entry.items:
            return None
        total = pitch - metrics.item_pitch
        for _line, text in entry.items:
            height = self.item_height(text, entry.convention)
            if height is None:
                return None
            total += height
        return total

    def height(self, document: str | ParsedDocument) -> int | None:
        """Total height of the document's entries (sp); None if any is unknown."""
        doc = parse_document(document) if isinstance(document, str) else document
        if doc is None:
            return None
        total = 0
        for entry in doc.entries:
            height = self.entry_height(doc, entry)
            if height is None:
                return None
            total += height
        return total

    def natural_height(self, document: str | ParsedDocument) -> int | None:
        """The whole document's height typeset without page breaks (sp): a
        wholly typeset document's, moved by the entries' difference."""
        height = self.height(document)
        if height is None or not self.anchors:
            return None
        model, natural, _shrink = self.anchors[0]
        return natural + height - model

    def overflow(self, document: str | ParsedDocument) -> int | None:
        """How far (sp) the document runs past what page one holds once its
        glue has shrunk as far as it goes; zero or less means it fits.
        The shrink is the anchor's (a few items more or less barely move it)."""
        natural = self.natural_height(document)
        if natural is None:
            return None
        return natural - self.text_height - self.anchors[0][2]

    def natural_fill(self, document: str | ParsedDocument) -> float | None:
        """Where the text would end, as a fraction of page one, if the page
        never ended. Above 1.0 - bottom margin means it does not fit."""
        natural = self.natural_height(document)
        if natural is None or not self.paper_height:
            return None
        return (self.text_top + natural) / self.paper_height

    def chars_per_line(self, conv: Convention | None = None) -> float | None:
        """Average characters of running regular-weight text one line holds."""
        metrics = self.conventions.get(conv.key) if conv else next(iter(self.conventions.values()), None)
        if metrics is None:
            return None
        font = metrics.fonts.get("r")
        if font is None:
            return None
        # English letter frequencies (per 1000 letters, incl. spaces at ~18%).
        sample = "the quick engineer designed reliable firmware and tested it against measured results"
        width = sum(font.width(ord(c)) for c in sample if c != " ") + sample.count(" ") * font.space
        return metrics.linewidth / (width / len(sample))


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split()]


def parse_probe_output(info: str, plan: _ProbePlan) -> LayoutMetrics | None:
    """Read the probe's Info string back into metrics."""
    fonts: dict[str, FontMetrics] = {}
    raw_conventions: dict[str, dict[str, Any]] = {}
    heights: dict[str, int] = {}
    paper = 0
    area: list[int] = []
    badness: dict[str, dict[int, int]] = {}
    current_font: FontMetrics | None = None
    current_conv: dict[str, Any] | None = None
    for part in info.split("|")[1:]:
        tag, _, rest = part.partition(" ")
        kind, name = tag[:1], tag[1:]
        if kind == "F":
            values = _ints(rest)
            current_font = FontMetrics(values[0], values[1], values[2], values[3], values[4], {}, {})
            fonts[name] = current_font
        elif kind == "W" and current_font is not None:
            codes = [21, 22, *range(33, 127)]
            current_font.widths = dict(zip(codes, _ints(rest)))
        elif kind == "K" and current_font is not None:
            for triple in rest.split():
                a, b, adjust = triple.split(".")
                current_font.pairs[(int(a), int(b))] = int(adjust)
        elif kind == "C":
            current_conv = {"values": _ints(rest), "fonts": {}}
            raw_conventions[name] = current_conv
        elif kind == "S" and current_conv is not None:
            current_conv["sf"] = dict(zip(range(33, 127), _ints(rest)))
        elif kind == "U" and current_conv is not None:
            current_conv["fonts"][name] = rest.strip()
        elif kind == "H":
            heights[name] = int(rest)
        elif kind == "P":
            paper = int(rest)
        elif kind == "T":
            area = _ints(rest)
        elif kind == "B":
            owner, _, squeeze = name.partition(".")
            badness.setdefault(owner, {})[int(squeeze)] = int(rest)
    if not paper:
        return None
    conventions: dict[tuple, ConventionMetrics] = {}
    for key, (measure_id, one, two, wrapped) in plan.convention_tags.items():
        raw = raw_conventions.get(measure_id)
        if raw is None or one not in heights or two not in heights or wrapped not in heights:
            return None
        v = raw["values"]
        try:
            used = {slot: fonts[fid] for slot, fid in raw["fonts"].items()}
        except KeyError:
            return None
        if "r" not in used:
            return None
        conventions[key] = ConventionMetrics(
            linewidth=v[0], baselineskip=v[1], rightskip=(v[2], v[3], v[4], v[5], v[6]),
            leftskip=v[7], spaceskip=v[8], xspaceskip=v[9], linepenalty=v[10],
            pretolerance=v[11], tolerance=v[12], hyphenpenalty=v[13], exhyphenpenalty=v[14],
            doublehyphendemerits=v[15], finalhyphendemerits=v[16], adjdemerits=v[17],
            sfcodes=raw.get("sf", {}), fonts=used,
            item_pitch=heights[two] - heights[one],
            line_pitch=heights[wrapped] - heights[one],
        )
    entry_pitch = {
        key: heights[one] - heights[without]
        for key, (one, without) in plan.entry_tags.items()
        if one in heights and without in heights
    }
    if len(area) != 3 or any(name not in heights for name in plan.whole_tags):
        return None
    return LayoutMetrics(
        paper_height=paper, conventions=conventions, entry_pitch=entry_pitch,
        text_top=area[0], text_height=area[1], topskip=area[2],
        whole=[heights[name] for name in plan.whole_tags],
        shrink=[_shrink_from(badness.get(name, {})) for name in plan.whole_tags],
    )


def _shrink_from(badness: dict[int, int]) -> int:
    """Total vertical shrink (sp) from badness readings {squeeze: badness}.

    Squeezed by x within a shrink S, TeX's badness is about 100*(x/S)^3, so
    S = x*(100/b)^(1/3); past S the box is overfull (1000000). The largest
    squeeze that still fits with b >= 1 gives the finest reading; one that
    fits with b = 0 only bounds S from below."""
    fitting = [(squeeze, bad) for squeeze, bad in badness.items() if bad <= 100]
    if not fitting:
        return 0
    squeeze, bad = max(fitting)
    if bad < 1:
        return squeeze
    return round(squeeze * (100 / bad) ** (1 / 3))


_CACHE: OrderedDict[str, LayoutMetrics | None] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_SIZE = 32


def probe_info(pdf_bytes: bytes | None, key: str = LAYOUT_INFO_KEY) -> str | None:
    if not pdf_bytes:
        return None
    try:
        from pypdf import PdfReader

        info = PdfReader(io.BytesIO(pdf_bytes)).metadata or {}
        value = info.get(key)
        return str(value) if value else None
    except Exception:
        return None


TEXT_AREA_INFO_KEY = "/JobbotTextArea"
_TEXT_AREA: OrderedDict[str, tuple[float, float] | None] = OrderedDict()


def text_area_bottom(latex_document: str, compiler: Callable[[str], Any]) -> tuple[float, float] | None:
    """(where page one's text area ends as a fraction of the paper height, the
    paper height in pt) under this document's preamble, from one tiny compile
    per preamble. A full page's lowest baseline sits there, so it is the fill
    a page with no room left measures: 0.954 with a 0.5in bottom margin, 0.977
    with 0.25in. None when the compile cannot report it."""
    begin = latex_document.find("\\begin{document}")
    if begin < 0:
        return None
    preamble = latex_document[:begin]
    key = hashlib.sha256(preamble.encode("utf-8")).hexdigest()
    with _CACHE_LOCK:
        if key in _TEXT_AREA:
            _TEXT_AREA.move_to_end(key)
            return _TEXT_AREA[key]
    probe = (
        preamble + "\\begin{document}\n"
        "\\edef\\jbtextarea{\\number\\paperheight\\space\\number\\dimexpr1in+\\voffset+\\topmargin"
        "+\\headheight+\\headsep+\\textheight\\relax}\n"
        "\\ifdefined\\pdfinfo\\pdfinfo{" + TEXT_AREA_INFO_KEY + " (\\jbtextarea)}\\else"
        "\\special{pdf:docinfo<<" + TEXT_AREA_INFO_KEY + " (\\jbtextarea)>>}\\fi\n"
        "x\n\\end{document}\n"
    )
    result = compiler(probe)
    info = probe_info(getattr(result, "pdf_bytes", None), TEXT_AREA_INFO_KEY) if getattr(result, "status", None) == "ok" else None
    area = None
    try:
        paper, bottom = _ints(info or "")
        if 0 < bottom <= paper:
            area = (bottom / paper, paper / 65536)
    except ValueError:
        pass
    if getattr(result, "status", None) != "ok":
        # A failed compile (a timeout under load) says nothing about this
        # preamble; caching its None would skip the probe for the process's life.
        return area
    with _CACHE_LOCK:
        _TEXT_AREA[key] = area
        while len(_TEXT_AREA) > _CACHE_SIZE:
            _TEXT_AREA.popitem(last=False)
    return area


def measure_layout(
    documents: list[str], compiler: Callable[[str], Any], whole: int = 1
) -> LayoutMetrics | None:
    """Metrics covering every entry of ``documents``, from one probe compile.
    The first ``whole`` documents are typeset entire (``build_probe``)."""
    parsed = [doc for doc in (parse_document(d) for d in documents) if doc is not None]
    if not parsed:
        return None
    plan = build_probe(parsed, whole)
    key = hashlib.sha256((PROBE_VERSION + plan.document).encode("utf-8")).hexdigest()
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    result = compiler(plan.document)
    info = probe_info(getattr(result, "pdf_bytes", None)) if getattr(result, "status", None) == "ok" else None
    metrics = parse_probe_output(info, plan) if info else None
    if metrics is not None:
        for doc, natural, shrink in zip(parsed, metrics.whole, metrics.shrink):
            model = metrics.height(doc)
            if model is not None:
                metrics.anchors.append((model, natural, shrink))
    if getattr(result, "status", None) != "ok":
        return metrics  # as above: a failed compile is not a measurement
    with _CACHE_LOCK:
        _CACHE[key] = metrics
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return metrics


# ---------------------------------------------------------------------------
# LaTeX bullet -> boxes, glue and penalties
# ---------------------------------------------------------------------------

_FONT_ARG = {
    "textbf": "b", "textit": "i", "emph": "i", "textsl": "i",
    "textup": "r", "textrm": None, "textnormal": "r", "textmd": "r",
    "texttt": None, "textsc": None, "textsf": None, "underline": None,
    "uline": None, "mbox": None, "text": None, "url": None, "nolinkurl": None,
    "textsuperscript": None, "textsubscript": None,
}
_FONT_DECL = {
    "bfseries": "b", "bf": "b", "itshape": "i", "it": "i", "em": "i",
    "slshape": "i", "sl": "i", "normalfont": "r", "rmfamily": None,
    "mdseries": "r", "upshape": "r",
}
_SYMBOLS = {
    "ldots": "...", "dots": "...", "textellipsis": "...", "textasciitilde": "~",
    "texttimes": "x", "textbar": "|", "textendash": "\x15", "textemdash": "\x16",
    "textdegree": "o", "textbullet": "o", "LaTeX": "LaTeX", "TeX": "TeX",
    "textquotedbl": '"', "textbackslash": "/", "textless": "<", "textgreater": ">",
    "textunderscore": "_", "textasciicircum": "^", "textregistered": "O",
    "texttrademark": "TM", "textcopyright": "O", "copyright": "O", "S": "S",
    "pounds": "L", "euro": "C", "textdollar": "$", "textpercent": "%",
}
_MATH = {
    "sim": "~", "approx": "~", "times": "x", "pm": "+", "to": "M",
    "rightarrow": "M", "leftarrow": "M", "Rightarrow": "M", "leq": "=",
    "geq": "=", "le": "=", "ge": "=", "cdot": ".", "circ": "o", "mu": "u",
    "alpha": "a", "beta": "b", "sigma": "o", "Delta": "D", "ohm": "O",
    "Omega": "O", "pi": "n", "lambda": "l", "theta": "o", "degree": "o",
}
_UNICODE = {"\u2013": "\x15", "\u2014": "\x16", "\u2019": "'", "\u2018": "`",
            "\u201c": "``", "\u201d": "''", "\u2026": "...", "\u2022": "o",
            "\u00a0": "~", "\u00d7": "x", "\u2212": "-", "\u00b0": "o"}
_IGNORED = {
    "relax", "noindent", "hfill", "hfil", "unskip", "nobreak", "xspace",
    "small", "footnotesize", "normalsize", "large", "scriptsize", "selectfont",
    "strut", "leavevmode", "protect", "par", "vfill",
}


@dataclass(slots=True)
class _Box:
    width: int


@dataclass(slots=True)
class _Glue:
    width: int
    stretch: int
    shrink: int
    breakable: bool = True


@dataclass(slots=True)
class _Penalty:
    penalty: int
    flagged: bool = False


class _Builder:
    """Turns a bullet's LaTeX into TeX's horizontal list, approximately where
    TeX itself is exact (widths, kerns, ligature widths, space factors)."""

    def __init__(self, metrics: ConventionMetrics):
        self.metrics = metrics
        self.out: list[Any] = []
        self.sf = 1000
        self.prev: tuple[str, int] | None = None  # (font, code) of the last glyph
        self.pending_space: str | None = None

    def font(self, tag: str) -> FontMetrics:
        return self.metrics.fonts.get(tag) or self.metrics.fonts["r"]

    def flush_space(self) -> None:
        if self.pending_space is None:
            return
        font = self.font(self.pending_space)
        width, stretch, shrink = font.space, font.stretch, font.shrink
        sf = self.sf
        if sf != 1000:
            if sf >= 2000:
                width += font.extra
            stretch = stretch * sf // 1000
            shrink = shrink * 1000 // sf
        self.out.append(_Glue(width, stretch, shrink))
        self.pending_space = None
        self.prev = None

    def space(self, font: str) -> None:
        if self.out or self.pending_space is not None:
            if self.pending_space is None:
                self.pending_space = font

    def glyph(self, font: str, code: int) -> None:
        self.flush_space()
        metrics = self.font(font)
        width = metrics.width(code)
        if self.prev is not None and self.prev[0] == font:
            width += metrics.pairs.get((self.prev[1], code), 0)
        self.out.append(_Box(width))
        self.prev = (font, code)
        sf = self.metrics.sfcodes.get(code, 999 if 65 <= code <= 90 else 1000)
        if sf:
            self.sf = 1000 if (sf > 1000 and self.sf < 1000) else sf
        if code in (45, 21, 22):  # TeX's automatic discretionary after a hyphen
            self.out.append(_Penalty(self.metrics.exhyphenpenalty, flagged=True))

    def fixed(self, width: int, breakable: bool = False, shrink: int = 0) -> None:
        self.flush_space()
        self.out.append(_Glue(width, 0, shrink, breakable=breakable) if breakable or shrink else _Box(width))
        self.prev = None

    def boundary(self) -> None:
        self.prev = None


def _chars(builder: _Builder, font: str, text: str) -> None:
    index = 0
    while index < len(text):
        char = text[index]
        if char == "-":
            if text.startswith("---", index):
                builder.glyph(font, 22)
                index += 3
                continue
            if text.startswith("--", index):
                builder.glyph(font, 21)
                index += 2
                continue
        if char == "\x15":
            builder.glyph(font, 21)
        elif char == "\x16":
            builder.glyph(font, 22)
        elif char == "~":
            f = builder.font(font)
            builder.fixed(f.space, shrink=f.shrink)
        elif char.isspace():
            builder.space(font)
        elif ord(char) < 127:
            builder.glyph(font, ord(char))
        else:
            mapped = _UNICODE.get(char)
            if mapped is None:
                base = unicodedata.normalize("NFKD", char)[:1]
                mapped = base if base and ord(base) < 127 else "o"
            _chars(builder, font, mapped)
        index += 1


def _read_group(text: str, index: int) -> tuple[str, int]:
    """The braced argument starting at text[index] == '{' -> (content, next)."""
    depth, start = 0, index
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
        index += 1
    return text[start + 1 :], len(text)


def _skip_spaces(text: str, index: int) -> int:
    while index < len(text) and text[index] in " \t\n":
        index += 1
    return index


def _math(builder: _Builder, content: str) -> None:
    font = builder.font("r")
    width = 0
    index = 0
    while index < len(content):
        char = content[index]
        if char == "\\":
            match = re.match(r"\\([A-Za-z]+|.)", content[index:])
            name = match.group(1) if match else ""
            index += len(name) + 1
            mapped = _MATH.get(name, "%" if name == "%" else ("" if len(name) > 1 else name))
            width += sum(font.width(ord(c)) for c in mapped)
        elif char in "{}^_ ":
            index += 1
        else:
            width += font.width(ord(char)) if ord(char) < 127 else font.width(111)
            index += 1
    builder.fixed(width)
    builder.sf = 1000


def _walk(builder: _Builder, text: str, font: str) -> None:
    index = 0
    start = 0

    def emit_plain(until: int) -> None:
        if until > start:
            _chars(builder, font, text[start:until])

    while index < len(text):
        char = text[index]
        if char not in "\\{}$%":
            index += 1
            continue
        emit_plain(index)
        if char == "%":
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline + 1
        elif char == "{":
            content, index = _read_group(text, index)
            builder.boundary()
            _walk(builder, content, font)
            builder.boundary()
        elif char == "}":
            index += 1
            builder.boundary()
        elif char == "$":
            close = text.find("$", index + 1)
            close = len(text) if close < 0 else close
            _math(builder, text[index + 1 : close])
            index = close + 1
        else:  # backslash
            if index + 1 >= len(text):
                index += 1
            else:
                nxt = text[index + 1]
                if not nxt.isalpha():
                    index += 2
                    if nxt in "%&#$_":
                        builder.glyph(font, ord(nxt))
                    elif nxt in "{}":
                        builder.glyph(font, ord("(") if nxt == "{" else ord(")"))
                    elif nxt in " \n":
                        builder.flush_space()
                        f = builder.font(font)
                        builder.out.append(_Glue(f.space, f.stretch, f.shrink))
                        builder.boundary()
                    elif nxt == ",":
                        builder.fixed(builder.font(font).quad // 6)
                    elif nxt == ";":
                        builder.fixed(builder.font(font).quad * 5 // 18)
                    elif nxt == "\\":
                        builder.flush_space()
                        builder.out.append(_Penalty(-10000))
                    elif nxt in "'`^\"~=.":
                        pass  # accent: the accented letter follows
                else:
                    match = re.match(r"[A-Za-z]+", text[index + 1 :])
                    name = match.group(0) if match is not None else nxt  # a non-ASCII letter: one char
                    index = _skip_spaces(text, index + 1 + len(name))
                    if name in _FONT_ARG and index < len(text) and text[index] == "{":
                        content, index = _read_group(text, index)
                        builder.boundary()
                        _walk(builder, content, _FONT_ARG[name] or font)
                        builder.boundary()
                    elif name == "href" and index < len(text) and text[index] == "{":
                        _, index = _read_group(text, index)
                        index = _skip_spaces(text, index)
                        if index < len(text) and text[index] == "{":
                            content, index = _read_group(text, index)
                            _walk(builder, content, font)
                    elif name in _FONT_DECL:
                        builder.boundary()
                        _walk(builder, text[index:], _FONT_DECL[name] or font)
                        return
                    elif name in _SYMBOLS:
                        _chars(builder, font, _SYMBOLS[name])
                        if index < len(text) and text[index : index + 2] == "{}":
                            index += 2
                    elif name == "looseness" or name.endswith("penalty"):
                        match = re.match(r"\s*=?\s*-?\d+", text[index:])
                        index += match.end() if match else 0
                    elif name in _IGNORED:
                        pass
                    elif index < len(text) and text[index] == "{":
                        content, index = _read_group(text, index)
                        _walk(builder, content, font)
        start = index
    emit_plain(len(text))


def _elements(text: str, metrics: ConventionMetrics) -> list[Any]:
    builder = _Builder(metrics)
    _walk(builder, text.strip(), "r")
    builder.pending_space = None  # trailing space: TeX's \unskip before \par
    return builder.out


# ---------------------------------------------------------------------------
# Knuth-Plass
# ---------------------------------------------------------------------------

_INF_BAD = 10000


def _badness(t: int, s: int) -> int:
    """TeX's badness(t, s), integer arithmetic as in tex.web section 108."""
    if t == 0:
        return 0
    if s <= 0:
        return _INF_BAD
    if t <= 7230584:
        r = (t * 297) // s
    elif s >= 1663497:
        r = t // (s // 297)
    else:
        r = t
    if r > 1290:
        return _INF_BAD
    return (r * r * r + 0o400000) // 0o1000000


def _break_paragraph(elements: list[Any], m: ConventionMetrics) -> tuple[int, int, float] | None:
    """(lines TeX sets, fewest lines any feasible breaking reaches, last line fill).

    Breakpoints: interword glue (penalty 0, glue discarded) and the
    discretionary after a hyphen or dash. Lines use the right skip's stretch,
    which in a \\raggedright template is infinite, so a line is only ever
    "bad" when it has to shrink; TeX then prefers an extra line over a tight
    one (demerits (linepenalty + badness)^2), which is why counting characters
    against a line length is systematically short by a line on some bullets.
    """
    if not elements:
        return (1, 1, 0.0)
    n = len(elements)
    width = [0] * (n + 1)
    stretch = [0] * (n + 1)
    shrink = [0] * (n + 1)
    for i, el in enumerate(elements):
        w = st = sh = 0
        if isinstance(el, _Box):
            w = el.width
        elif isinstance(el, _Glue):
            w, st, sh = el.width, el.stretch, el.shrink
        width[i + 1] = width[i] + w
        stretch[i + 1] = stretch[i] + st
        shrink[i + 1] = shrink[i] + sh
    breaks: list[tuple[int, int, bool]] = [(0, 0, False)]  # (index, penalty, flagged)
    for i, el in enumerate(elements):
        if isinstance(el, _Glue) and el.breakable and i > 0 and isinstance(elements[i - 1], _Box):
            breaks.append((i, 0, False))
        elif isinstance(el, _Penalty) and el.penalty < 10000:
            breaks.append((i, el.penalty, el.flagged))
    breaks.append((n, -10000, False))  # the paragraph end (\parfillskip)
    rs_nat, rs_st, rs_order, rs_sh, rs_sh_order = m.rightskip
    line_width = m.linewidth - rs_nat - m.leftskip
    infinite = rs_order > 0 and rs_st > 0

    def start_of(k: int) -> int:
        idx, _, _ = breaks[k]
        if k == 0:
            return 0
        # Glue at the break is discarded, as is any glue right after it.
        j = idx + 1  # the break item itself, glue or penalty
        while j < n and isinstance(elements[j], (_Glue, _Penalty)):
            j += 1
        return j

    def line(a: int, b: int, last: bool, threshold: int):
        s = start_of(a)
        end = breaks[b][0]
        natural = width[end] - width[s]
        shortfall = line_width - natural
        if shortfall > 0:
            if infinite or last:
                return 0, 2
            bad = _badness(shortfall, stretch[end] - stretch[s] + (0 if rs_order else rs_st))
            fit = 0 if bad > 99 else 1 if bad > 12 else 2
        elif shortfall < 0:
            total = shrink[end] - shrink[s] + (0 if rs_sh_order else rs_sh)
            if -shortfall > total:
                return None
            bad = _badness(-shortfall, total)
            fit = 3 if bad > 12 else 2
        else:
            bad, fit = 0, 2
        if bad > threshold:
            return None
        return bad, fit

    def solve(threshold: int):
        # best[(k, fit)] = (demerits, lines, prev state)
        best: dict[tuple[int, int], tuple[int, int, Any]] = {(0, 2): (0, 0, None)}
        for b in range(1, len(breaks)):
            last = b == len(breaks) - 1
            pen, flagged = breaks[b][1], breaks[b][2]
            for (a, afit), (dem, count, _) in list(best.items()):
                if a >= b:
                    continue
                found = line(a, b, last, threshold)
                if found is None:
                    continue
                bad, fit = found
                d = m.linepenalty + bad
                d = d * d if abs(d) < 10000 else 100000000
                if 0 < pen < 10000:
                    d += pen * pen
                elif -10000 < pen < 0:
                    d -= pen * pen
                if breaks[a][2]:
                    if flagged:
                        d += m.doublehyphendemerits
                    elif last:
                        d += m.finalhyphendemerits
                if abs(fit - afit) > 1:
                    d += m.adjdemerits
                total = dem + d
                current = best.get((b, fit))
                if current is None or total < current[0]:
                    best[(b, fit)] = (total, count + 1, (a, afit))
        finals = [v for (k, _), v in best.items() if k == len(breaks) - 1]
        return min(finals, key=lambda v: v[0]) if finals else None

    def fewest(threshold: int) -> int | None:
        most: list[int | None] = [None] * len(breaks)
        most[0] = 0
        for b in range(1, len(breaks)):
            last = b == len(breaks) - 1
            for a in range(b):
                before, now = most[a], most[b]
                if before is None:
                    continue
                if line(a, b, last, threshold) is None:
                    continue
                if now is None or before + 1 < now:
                    most[b] = before + 1
        return most[-1]

    chosen = None
    threshold = m.pretolerance if m.pretolerance >= 0 else m.tolerance
    chosen = solve(threshold)
    if chosen is None:
        threshold = m.tolerance
        chosen = solve(threshold)
    if chosen is None:
        # Overfull somewhere (a word longer than the line): first fit.
        lines, used = 1, 0
        for el in elements:
            w = el.width if isinstance(el, (_Box, _Glue)) else 0
            if isinstance(el, _Glue) and el.breakable and used + w > line_width:
                lines, used = lines + 1, 0
                continue
            used += w
        return (lines, lines, min(1.0, used / line_width) if line_width else 0.0)
    lines = chosen[1]
    least = fewest(max(m.tolerance, threshold)) or lines
    # Last line: from the final break to the end.
    state = chosen[2]
    a = state[0] if state else 0
    s = start_of(a) if a else 0
    last_width = width[n] - width[s]
    return (lines, min(least, lines), max(0.0, min(1.0, last_width / line_width)) if line_width else 0.0)


# ---------------------------------------------------------------------------
# Autofit and page fill
# ---------------------------------------------------------------------------


def autofit(document: str, metrics: LayoutMetrics) -> tuple[str, int]:
    """Mark every env-style bullet TeX can set in one line fewer.

    Returns (document, sp saved). A bullet qualifies when some breaking with
    one line fewer keeps every line within its font's interword shrink. Braced
    item commands are skipped: the mark would sit inside the command's group
    and be gone before the paragraph ends.
    """
    doc = parse_document(document)
    if doc is None:
        return document, 0
    lines = list(doc.lines)
    saved = 0
    for entry in doc.entries:
        conv = entry.convention
        cm = metrics.convention(conv)
        if cm is None or conv.braced:
            continue
        for index, text in entry.items:
            body, fitted = _strip_autofit(text)
            if fitted:
                continue
            found = metrics._breaks(body, conv)
            if found and found[1] < found[0]:
                lines[index] = conv.item(AUTOFIT_PREFIX + body)
                saved += cm.line_pitch
    return "\n".join(lines), saved


def page_extents(pdf_bytes: bytes | None) -> list[tuple[float, float]] | None:
    """Per page: (top, bottom) text depth as fractions of the paper height."""
    if not pdf_bytes:
        return None
    try:
        from pypdf import PdfReader

        extents: list[tuple[float, float]] = []
        for page in PdfReader(io.BytesIO(pdf_bytes)).pages:
            height = float(page.mediabox.height)
            ys: list[float] = []

            def visit(text, cm, tm, _font, _size, ys=ys):
                y = tm[5] * cm[3] + cm[5]
                if text.strip() and y > 0:
                    ys.append(y)

            page.extract_text(visitor_text=visit)
            if ys and height:
                extents.append((1.0 - max(ys) / height, 1.0 - min(ys) / height))
            else:
                extents.append((0.0, 0.0))
        return extents
    except Exception:
        return None


def continuous_fill(extents: list[tuple[float, float]]) -> float | None:
    """How far down page one the text would reach if page one never ended."""
    if not extents:
        return None
    total = extents[0][1]
    for top, bottom in extents[1:]:
        if bottom > top:
            total += bottom - top
    return total
