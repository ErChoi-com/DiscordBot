from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402

import commands.handlers as handlers_module
from commands.handlers import (
    CMD_BEST_JOBS,
    CMD_BEST_JOBS_ALIAS,
    CMD_COMMANDS,
    CMD_JOB_SETTINGS,
    CMD_JOB_SETTINGS_ALIAS,
    CommandRouter,
    CMD_RESUME,
    CMD_RESUME_CHECK,
    CMD_SCRAPE,
    _command_matches,
    _ContentOverrideMessage,
    _expand_command_aliases,
    _extract_aggressiveness_flags,
    _extract_command_payload,
    _extract_llm_directive,
    MAX_LLM_DIRECTIVE_CHARS,
    parse_best_jobs_payload,
)


def test_expand_command_aliases_includes_slash_variants() -> None:
    aliases = _expand_command_aliases((CMD_JOB_SETTINGS, CMD_JOB_SETTINGS_ALIAS))

    assert CMD_JOB_SETTINGS in aliases
    assert CMD_JOB_SETTINGS_ALIAS in aliases
    assert "/jobsettings" in aliases
    assert "/jobsinit" in aliases


def test_command_matches_accepts_documented_slash_commands() -> None:
    assert _command_matches("/commands", "/commands", normalize=True)
    assert _command_matches("/jobsettings", "/jobsettings", normalize=True)
    assert _command_matches("/resume", "/resume", normalize=True)
    assert _command_matches("/resumebuild", "/resumebuild", normalize=True)
    assert _command_matches("/resumecheck", "/resumecheck", normalize=True)
    assert _command_matches("/scrape https://example.com", "/scrape", normalize=True)


def test_extract_command_payload_handles_slash_and_legacy_commands() -> None:
    assert _extract_command_payload("/scrape https://example.com", CMD_SCRAPE) == "https://example.com"
    assert _extract_command_payload(".scrape https://example.com", CMD_SCRAPE) == "https://example.com"


def test_extract_command_payload_supports_jobsettings_aliases() -> None:
    assert _extract_command_payload("/jobsettings", CMD_JOB_SETTINGS) == ""
    assert _extract_command_payload("/jobsinit", CMD_JOB_SETTINGS_ALIAS) == ""


def test_extract_command_payload_supports_commands_aliases() -> None:
    assert _extract_command_payload("/commands", CMD_COMMANDS) == ""


def test_extract_command_payload_supports_resumecheck_alias() -> None:
    assert _extract_command_payload("/resumecheck", CMD_RESUME_CHECK) == ""
    assert _extract_command_payload(".resumecheck", CMD_RESUME_CHECK) == ""


def test_extract_command_payload_supports_resumebuild_aliases() -> None:
    assert _extract_command_payload("/resumebuild", CMD_RESUME) == ""
    assert _extract_command_payload("/ernestresume", CMD_RESUME) == ""


# Words a target can hold, including one that only looks like a flag.
_TARGET_WORDS = ["ricky", "disappoints", "shane", "--aggressiveperson", "Ünï", "o'neil", "x-y", "strongly"]
_FLAGS = {"": (False, False), "--aggressive": (True, False), "--strongaggressive": (True, True)}
_STEERS = ["lead with the embedded work", "keep it  to\none page", "emphasise the tutoring",
           "see https://en.wikipedia.org/wiki/Foo_(bar) for tone", "avoid sounding --aggressive in the summary"]


def _resume_command(rng):
    """A .resumebuild line as people type it: a target of zero to three words,
    at most one mode flag in any case, up to two (steers), each anywhere."""
    words = rng.sample(_TARGET_WORDS, rng.randint(0, 3))
    flag = rng.choice(sorted(_FLAGS))
    tokens = list(words)
    if flag:
        tokens.insert(rng.randint(0, len(tokens)), rng.choice([str.lower, str.upper, str.title])(flag))
    steers = rng.sample(_STEERS, rng.randint(0, 2))
    for steer in steers:
        tokens.insert(rng.randint(0, len(tokens)), f"({steer})")
    in_order = [s for tok in tokens for s in steers if tok == f"({s})"]
    return ".resumebuild " + " ".join(tokens), words, _FLAGS[flag], in_order


def test_a_resume_command_parses_into_its_target_mode_and_steers() -> None:
    """Steers come out first (a flag inside one must not count), then the
    flag; what is left is exactly the target, whatever order it was typed in.
    One rule in place of the nine examples that each placed the flag or steer
    somewhere else."""
    def parse(raw):
        content, directive = _extract_llm_directive(raw)
        content, aggressive, strong = _extract_aggressiveness_flags(content)
        return _extract_command_payload(content, CMD_RESUME), (aggressive, strong), directive

    def holds(case, parsed):
        _, words, flags, steers = case
        target, got_flags, directive = parsed
        assert target == " ".join(words)
        assert got_flags == flags
        assert directive == "; ".join(" ".join(s.split()) for s in steers)
    P.postcondition(lambda case: parse(case[0]), _resume_command, holds, seeds=range(1500))


def test_a_steer_cut_from_the_middle_of_a_name_leaves_the_name_whole() -> None:
    content, directive = _extract_llm_directive(".resumebuild ricky (more figures) disappoints")
    assert _extract_command_payload(content, CMD_RESUME) == "ricky disappoints"
    assert directive == "more figures"


def test_extract_llm_directive_captures_and_strips_parenthesised_span() -> None:
    content, directive = _extract_llm_directive(
        ".resumebuild (lead with the embedded work)"
    )
    assert directive == "lead with the embedded work"
    assert content.strip() == ".resumebuild"


def test_extract_llm_directive_absent_leaves_content_untouched() -> None:
    content, directive = _extract_llm_directive(".resumebuild ricky disappoints")
    assert directive == ""
    assert content == ".resumebuild ricky disappoints"


def test_extract_llm_directive_consumes_nested_parens_whole() -> None:
    """A parenthesised URL must not leave residue that becomes a username.

    `\\(([^()]*)\\)` would capture just "bar" here and leave the rest of the
    span behind, which then fails target resolution.
    """
    raw = ".resumebuild (see https://en.wikipedia.org/wiki/Foo_(bar) for tone)"
    content, directive = _extract_llm_directive(raw)
    assert directive == "see https://en.wikipedia.org/wiki/Foo_(bar) for tone"
    assert _extract_command_payload(content, ".resumebuild") == ""


def test_extract_llm_directive_treats_unclosed_paren_as_directive() -> None:
    """Silently ignoring an unclosed "(" left the whole span as a username."""
    content, directive = _extract_llm_directive(".resumebuild (lead with embedded")
    assert directive == "lead with embedded"
    assert _extract_command_payload(content, ".resumebuild") == ""


def test_extract_llm_directive_is_length_bounded() -> None:
    content, directive = _extract_llm_directive(f".resumebuild ({'x' * 5000})")
    assert len(directive) == MAX_LLM_DIRECTIVE_CHARS


def test_extract_llm_directive_handles_empty_group() -> None:
    content, directive = _extract_llm_directive(".resumebuild ()")
    assert directive == ""
    assert content.strip() == ".resumebuild"


def test_content_override_message_reports_new_content_and_delegates_rest() -> None:
    class _FakeMessage:
        def __init__(self) -> None:
            self.content = ".resumebuild ricky --aggressive"
            self.channel = "channel-sentinel"
            self.author = "author-sentinel"

        def to_reference(self, fail_if_not_exists: bool = False):
            return ("ref", fail_if_not_exists)

    real = _FakeMessage()
    wrapped = _ContentOverrideMessage(real, ".resumebuild ricky")

    assert wrapped.content == ".resumebuild ricky"
    assert real.content == ".resumebuild ricky --aggressive"  # original untouched
    assert wrapped.channel == "channel-sentinel"
    assert wrapped.author == "author-sentinel"
    assert wrapped.to_reference(fail_if_not_exists=True) == ("ref", True)


def test_every_command_constant_has_slash_alias() -> None:
    command_constants = {
        name: value
        for name, value in handlers_module.__dict__.items()
        if name.startswith("CMD_") and isinstance(value, str)
    }

    missing_aliases: list[str] = []
    for name, command in command_constants.items():
        aliases = handlers_module._COMMAND_ALIASES.get(command, ())
        if not any(alias.startswith("/") for alias in aliases):
            missing_aliases.append(name)

    assert not missing_aliases, f"Commands without slash aliases: {missing_aliases}"


def test_command_router_init_does_not_seed_profile_cache(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[object, object]] = []

    def _fake_ensure_profile_cache(*args, **kwargs):
        calls.append((args, kwargs))
        return tmp_path / "unused"

    monkeypatch.setattr(handlers_module, "ensure_profile_cache", _fake_ensure_profile_cache)

    class _Config:
        resume_profiles_dir = tmp_path / "resumes"
        resume_cache_dir = tmp_path / ".resume_cache"
        main_user_profile_key = "owner-profile"

    _Config.resume_profiles_dir.mkdir(parents=True, exist_ok=True)
    _Config.resume_cache_dir.mkdir(parents=True, exist_ok=True)

    class _Store:
        pass

    class _WatcherManager:
        pass

    from services.health import WatcherHealthTracker
    CommandRouter(client=object(), config=_Config(), store=_Store(), watcher_manager=_WatcherManager(), health=WatcherHealthTracker())

    assert calls == []


def test_extract_command_payload_supports_resumecoverbuild_aliases() -> None:
    from commands.handlers import CMD_RESUME_COVER

    assert _extract_command_payload("/resumecoverbuild", CMD_RESUME_COVER) == ""
    assert _extract_command_payload(".resumecoverbuild ricky", CMD_RESUME_COVER) == "ricky"
    assert _command_matches("/cover", "/cover", normalize=True)
    assert _command_matches("/coverbuild", "/coverbuild", normalize=True)


def test_resumecoverbuild_does_not_shadow_resumebuild() -> None:
    from commands.handlers import CMD_RESUME_COVER

    # Token-boundary matching: the longer command must never match the
    # shorter command's prefix and vice versa.
    assert not _command_matches(".resumecoverbuild", CMD_RESUME, normalize=True)
    assert not _command_matches(".resumebuild", CMD_RESUME_COVER, normalize=True)
    assert _extract_command_payload(".resumecoverbuild", CMD_RESUME) == ""


# ---------------------------------------------------------------------------
# .bestjobs argument parsing
# ---------------------------------------------------------------------------

def test_best_jobs_aliases_are_registered() -> None:
    aliases = _expand_command_aliases((CMD_BEST_JOBS, CMD_BEST_JOBS_ALIAS))

    assert ".bestjobs" in aliases
    assert ".best" in aliases
    assert "/bestjobs" in aliases
    assert "/best" in aliases


def test_best_jobs_payload_defaults_to_a_day_of_the_owner_profile() -> None:
    assert parse_best_jobs_payload("") == ("day", 10, None, True, None)


def test_best_jobs_payload_reads_tokens_in_any_order() -> None:
    """Tokens are identified by shape, so the user need not remember an order:
    at most one window (any synonym), count, profile and --fast, shuffled."""
    windows = {"day": "day", "today": "day", "d": "day", "24h": "day", "1d": "day",
               "week": "week", "weekly": "week", "w": "week", "7d": "week"}

    def tokens(rng):
        return [tok for tok in (rng.choice([""] + sorted(windows)), rng.choice(["", str(rng.randint(1, 25))]),
                                rng.choice(["", "ricky", "Ünï"]), rng.choice(["", "--fast"])) if tok]

    P.order_independent(lambda toks: parse_best_jobs_payload(" ".join(toks)), tokens, seeds=range(400))

    def holds(toks, parsed):
        window, limit, profile, enrich, error = parsed
        assert error is None
        assert window == next((windows[t] for t in toks if t in windows), "day")
        assert limit == next((int(t) for t in toks if t.isdigit()), 10)
        assert profile == next((t for t in toks if t in ("ricky", "Ünï")), None)
        assert enrich == ("--fast" not in toks)
    P.postcondition(lambda toks: parse_best_jobs_payload(" ".join(toks)), tokens, holds, seeds=range(400))


def test_a_bare_seven_is_a_count_not_a_week() -> None:
    """7 once also meant "week", so `.best day 7` read as a week of 10."""
    assert parse_best_jobs_payload("day 7") == ("day", 7, None, True, None)
    assert parse_best_jobs_payload("7 day") == ("day", 7, None, True, None)


def test_best_jobs_payload_rejects_an_out_of_range_count() -> None:
    *_, error = parse_best_jobs_payload("999")
    assert error is not None and "between 1 and" in error

    *_, zero_error = parse_best_jobs_payload("0")
    assert zero_error is not None


def test_best_jobs_payload_rejects_multiple_unknown_tokens() -> None:
    """Two leftover words is a typo, not a profile name -- guessing which one
    was meant would silently rank the wrong profile."""
    _, _, profile, _, error = parse_best_jobs_payload("week ricky shane")
    assert profile is None
    assert error is not None and "Unrecognized options" in error


def test_best_jobs_fast_flag_disables_description_fetching() -> None:
    """Enrichment is the slow stage, so it needs an explicit escape hatch."""
    assert parse_best_jobs_payload("week --fast") == ("week", 10, None, False, None)
    # The flag must not be mistaken for a profile name.
    assert parse_best_jobs_payload("--fast ricky") == ("day", 10, "ricky", False, None)
    assert parse_best_jobs_payload("week")[3] is True
