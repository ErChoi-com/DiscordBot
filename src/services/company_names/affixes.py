"""Affixes a platform stamps on its tenants' names, learned from the names.

JazzHR titles every board "<name> - Career Page", ApplicantPro "Job Listings -
<name> Jobs". A word run that starts or ends most of one platform's names is
that vendor's template, not part of anybody's name; a run that starts or ends
only a few of them is part of those names ("Credit Union", "Country Club").

Where the line sits was measured on 1,695 live tenants over 13 platforms
(scripts/company_name_affixes.py): templates start or end 12-100% of a
platform's names, the commonest real name words ("The", "City of", "Health")
at most 6%. min_share sits in that gap. The one thing a share alone gets wrong
is a run that extends a template -- Jobvite's "<name> Careers" is 100%,
"<name> Group Careers" 10% -- so a run must also cover min_parent of the
shorter run it extends.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable

Words = tuple[str, ...]


def norm_word(word: str) -> str:
    # "Inc." and "Inc", "Jobs," and "Jobs" are the same affix word.
    return word.lower().strip(".,")


class Affixes:
    """A learned set of leading and trailing word runs, and how to cut them.

    Immutable: a relearn makes a new one, so a reader never sees half of one.
    """

    def __init__(self, prefixes: Iterable[Words] = (), suffixes: Iterable[Words] = ()) -> None:
        # Longest first, so "- career page" goes before a bare "page".
        self.prefixes: tuple[Words, ...] = tuple(sorted(set(prefixes), key=lambda a: (-len(a), a)))
        self.suffixes: tuple[Words, ...] = tuple(sorted(set(suffixes), key=lambda a: (-len(a), a)))
        self.vocabulary = frozenset(w for a in (*self.prefixes, *self.suffixes) for w in a)

    def __bool__(self) -> bool:
        return bool(self.prefixes or self.suffixes)

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Affixes) and self.prefixes == other.prefixes
                and self.suffixes == other.suffixes)

    def __hash__(self) -> int:
        return hash((self.prefixes, self.suffixes))

    def __repr__(self) -> str:
        return f"Affixes(prefixes={self.prefixes!r}, suffixes={self.suffixes!r})"

    @property
    def fingerprint(self) -> str:
        """Stable across processes and runs, unlike hash()."""
        text = repr((self.prefixes, self.suffixes)).encode("utf-8")
        return hashlib.sha1(text).hexdigest()[:12]

    def covers(self, text: str) -> bool:
        """Whether every word of *text* is template vocabulary ("Jobs bei")."""
        words = [norm_word(w) for w in re.split(r"[\s\-–—|:]+", text) if w.strip(".,")]
        return bool(words) and all(w in self.vocabulary for w in words)

    def strip(self, text: str) -> str:
        """Cut learned affixes off both ends, never the last word."""
        words = text.split()
        changed = True
        while changed:
            changed = False
            low = [norm_word(w) for w in words]
            for affix in self.prefixes:
                if len(affix) < len(words) and tuple(low[:len(affix)]) == affix:
                    words, changed = words[len(affix):], True
                    break
            low = [norm_word(w) for w in words]
            for affix in self.suffixes:
                if len(affix) < len(words) and tuple(low[-len(affix):]) == affix:
                    words, changed = words[:-len(affix)], True
                    break
        return " ".join(words).strip(" -–—|:,")


NO_AFFIXES = Affixes()


class AffixLearner:
    """Learns the affixes on at least min_share of a set of names.

    A platform needs min_names distinct names before anything is learned, and
    an affix at least min_count of them, so a handful of tenants that happen
    to share a word is not a template. A fleet too small for that still
    learns an affix nearly all of it carries (small_share of small_names) --
    a 12-tenant JazzHR fleet that all end "- Career Page".

    keep (the affixes learned last time) only has to hold at keep_ratio of
    the thresholds, so an affix near the line does not flip on and off, and
    the labels with it, from one cycle to the next.

    ignore is words some fixed rule already cuts (legal forms): an affix made
    of nothing else is left to that rule, which cuts "Co., Inc." whole where
    a learned "inc" would strand the "Co.".
    """

    def __init__(self, min_share: float = 0.15, min_count: int = 8, min_names: int = 30,
                 small_share: float = 0.5, small_names: int = 10, min_parent: float = 0.5,
                 max_words: int = 4, keep_ratio: float = 0.75,
                 ignore: Iterable[str] = ()) -> None:
        self.ignore = frozenset(ignore)
        self.min_share = min_share
        self.min_count = min_count
        self.min_names = min_names
        self.small_share = small_share
        self.small_names = small_names
        self.min_parent = min_parent
        self.max_words = max_words
        self.keep_ratio = keep_ratio

    def learn(self, names: Iterable[str], keep: Affixes = NO_AFFIXES) -> Affixes:
        # Distinct names: one employer with forty Workday tenants of the same
        # name must not manufacture a template out of its own name.
        split = [n.split() for n in {" ".join(n.split()).lower()
                                     for n in names if isinstance(n, str)} if n]
        total = len(split)
        if total >= self.min_names:
            share, count = self.min_share, self.min_count
        elif total >= self.small_names:
            share, count = self.small_share, 0
        else:
            return NO_AFFIXES
        prefixes: Counter[Words] = Counter()
        suffixes: Counter[Words] = Counter()
        for words in split:
            low = [norm_word(w) for w in words]
            # Every run but the whole name: an affix always leaves a name behind.
            for k in range(1, min(self.max_words, len(low) - 1) + 1):
                prefixes[tuple(low[:k])] += 1
                suffixes[tuple(low[-k:])] += 1
        need = max(count, share * total)
        return Affixes(self._passing(prefixes, need, set(keep.prefixes), lambda a: a[:-1]),
                       self._passing(suffixes, need, set(keep.suffixes), lambda a: a[1:]))

    def _passing(self, counts: Counter[Words], need: float, kept: set[Words],
                 parent_of) -> list[Words]:
        passing = []
        for affix, n in counts.items():
            if not any(affix) or all(w in self.ignore for w in affix):
                continue
            ratio = self.keep_ratio if affix in kept else 1.0
            if n < need * ratio:
                continue
            parent = parent_of(affix)
            if parent and n < self.min_parent * ratio * counts[parent]:
                continue
            passing.append(affix)
        return passing


class PlatformAffixes:
    """Per-platform raw names and the affixes learned from them.

    No I/O and no cleaning: it is handed raw names, says what each platform's
    affixes are, and relearns a platform only once its name count has grown by
    relearn_growth since the last learn -- a rare, cheap event, not a per-row
    one.
    """

    def __init__(self, learner: AffixLearner | None = None, relearn_growth: float = 0.10) -> None:
        self._learner = learner or AffixLearner()
        self._growth = relearn_growth
        self._raws: dict[str, set[str]] = {}  # quality: allow QD004 (bounded: one per ATS platform)
        self._learned_at: dict[str, int] = {}  # quality: allow QD004 (bounded: one per ATS platform)
        self._affixes: dict[str, Affixes] = {}  # quality: allow QD004 (bounded: one per ATS platform)

    def add(self, platform: str, raw: str) -> None:
        raw = " ".join(raw.split())
        if raw:
            self._raws.setdefault(platform, set()).add(raw)

    def affixes(self, platform: str) -> Affixes:
        return self._affixes.get(platform, NO_AFFIXES)

    def platforms(self) -> list[str]:
        return sorted(self._raws)

    def relearn(self, force: bool = False) -> list[str]:
        """Relearn the platforms that grew enough. Returns those whose affixes changed."""
        changed = []
        for platform, raws in self._raws.items():
            size, last = len(raws), self._learned_at.get(platform)
            if not force and last is not None and size < last * (1 + self._growth):
                continue
            self._learned_at[platform] = size
            old = self.affixes(platform)
            new = self._learner.learn(raws, keep=old)
            if new != old:
                self._affixes[platform] = new
                changed.append(platform)
        return changed
