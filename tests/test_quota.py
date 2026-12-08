"""Per-member shares of the expensive LLM-backed commands.

These drive the real policy resolution, the real store round-trip and the real
scaling helpers -- the only thing stubbed is Discord itself, which is replaced
by plain objects carrying the ids and roles the resolver reads.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import quota  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402
from state.store import RuntimeStore  # noqa: E402


# ---------------------------------------------------------------------------
# Parsing the argument
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Resolution order
# ---------------------------------------------------------------------------


def test_the_default_default_changes_nothing():
    """Adding quotas to a server that never configured them must not silently
    degrade it."""
    assert quota.allowance_for(quota.QuotaPolicy(), user_id=5).full


# ---------------------------------------------------------------------------
# What a share actually does
# ---------------------------------------------------------------------------


def test_optional_passes_drop_in_order_of_cost():
    """A reduced share loses marginal passes first and the core generation
    last, so a cheaper resume is still a resume."""
    assert quota.Allowance(1.0).permits("skills_rewrite")
    assert not quota.Allowance(0.7).permits("skills_rewrite")
    assert quota.Allowance(0.7).permits("grounding_audit")
    assert not quota.Allowance(0.5).permits("grounding_audit")
    assert quota.Allowance(0.5).permits("domain_fit_audit")
    assert not quota.Allowance(0.3).permits("domain_fit_audit")


def test_an_unregistered_feature_is_permitted():
    """A new pass added elsewhere must not silently vanish for every non-owner
    because nobody remembered to register a threshold here."""
    assert quota.Allowance(0.1).permits("some_future_pass")


def test_a_zero_share_blocks_the_command():
    assert quota.Allowance(0.0).blocked
    assert quota.Allowance(0.0).describe() == "no access"


def test_describe_names_what_a_share_gives_up():
    text = quota.Allowance(0.5).describe()
    assert "50%" in text
    assert "skills_rewrite" in text and "grounding_audit" in text
    assert "domain_fit_audit" not in text        # still affordable at 0.5


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_a_policy_survives_a_store_round_trip(tmp_path: Path):
    path = tmp_path / "state.json"
    store = RuntimeStore(path)
    store.set_quota_policy(
        123, quota.QuotaPolicy(default_share=0.5, role_shares={10: 0.8},
                               user_shares={5: 0.2})
    )

    reloaded = RuntimeStore(path)
    reloaded.load()
    policy = reloaded.get_quota_policy(123)

    assert policy.default_share == 0.5
    assert policy.role_shares == {10: 0.8}
    assert policy.user_shares == {5: 0.2}


def test_an_unconfigured_guild_gets_defaults(tmp_path: Path):
    store = RuntimeStore(tmp_path / "state.json")
    assert store.get_quota_policy(999).default_share == quota.DEFAULT_SHARE
    assert store.get_quota_policy(None).default_share == quota.DEFAULT_SHARE


def test_a_corrupt_entry_costs_that_entry_not_the_bot():
    """Read on every command and at startup, so tolerance matters more than
    strictness."""
    policy = quota.QuotaPolicy.from_dict({
        "default_share": "not a number",
        "role_shares": {"10": 0.8, "bad": 0.5, "11": 7.0},
        "user_shares": "not a dict",
    })

    assert policy.default_share == quota.DEFAULT_SHARE   # fell back
    assert policy.role_shares == {10: 0.8}               # bad id and 7.0 dropped
    assert policy.user_shares == {}



# ---------------------------------------------------------------------------
# Command parsing
# ---------------------------------------------------------------------------

def test_quota_payloads_parse_into_action_target_value():
    from commands.handlers import parse_quota_payload

    assert parse_quota_payload("") == ("show", "", "")
    assert parse_quota_payload("default 0.5") == ("default", "", "0.5")
    assert parse_quota_payload("user <@123> 0.3") == ("user", "<@123>", "0.3")
    assert parse_quota_payload("role <@&99> 0.7") == ("role", "<@&99>", "0.7")
    assert parse_quota_payload("clear user <@123>") == ("clear", "user", "<@123>")
    assert parse_quota_payload("wat") == ("unknown", "", "")


def test_quota_command_is_reachable_through_dispatch(tmp_path: Path):
    """Regression: handle_quota was fully implemented (and documented in the
    `.cmd` cheatsheet as owner-only) but was never added to
    CommandRouter.handlers, so typing `.quota` in Discord silently did
    nothing -- dispatch() fell through every other handler and returned
    False without ever calling it. Caught by auditing what actually responds
    to the command, not just what parse_quota_payload does in isolation.
    """
    import asyncio

    from commands.handlers import CommandRouter
    from services.health import WatcherHealthTracker
    from watchers.manager import WatcherManager

    class _Config:
        resume_profiles_dir = tmp_path / "resumes"
        resume_cache_dir = tmp_path / ".resume_cache"
        base_dir = tmp_path
        main_user_profile_key = "owner-profile"

    _Config.resume_profiles_dir.mkdir(parents=True, exist_ok=True)
    _Config.resume_cache_dir.mkdir(parents=True, exist_ok=True)

    store = RuntimeStore(tmp_path / ".bot_state.json")
    health = WatcherHealthTracker()
    manager = WatcherManager(client=object(), config=_Config(), store=store, health=health)
    router = CommandRouter(
        client=object(), config=_Config(), store=store, watcher_manager=manager, health=health
    )

    class _Channel:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send(self, content=None, **kwargs):
            self.sent.append(content or "")
            return type("SentMessage", (), {"id": 1})()

    channel = _Channel()
    message = type("FakeMessage", (), {
        "content": ".quota",
        "channel": channel,
        "author": type("Author", (), {"id": 7, "name": "owner"})(),
        "guild": type("Guild", (), {"id": 555, "owner_id": 7})(),
        "id": 1,
        "to_reference": lambda self, fail_if_not_exists=False: None,
    })()

    async def dispatch() -> bool:
        for handler in router.handlers:
            if await handler(message):
                return True
        return False

    handled = asyncio.run(dispatch())

    assert handled is True, ".quota is not reachable through CommandRouter.dispatch()"
    assert channel.sent, "handle_quota ran but sent no response"


def test_a_router_without_a_store_still_runs_its_commands():
    """The quota lookup must fail open. A limiter that can take a command down
    is worse than no limiter -- caught by the resume wiring tests, which build
    a router with no persistence at all."""
    from commands.handlers import CommandRouter

    router = object.__new__(CommandRouter)
    message = type(
        "M", (), {"guild": None, "author": type("A", (), {"id": 5, "roles": []})()}
    )()

    allowance = CommandRouter._member_allowance(router, message)
    assert allowance.full
    assert not allowance.blocked


# ── templates ────────────────────────────────────────────────────────────────

def _share_texts(rng):
    """A share as a chat command might carry it -- a number in or out of range,
    spaced, as text or a float -- paired with what it should read as; or junk."""
    if rng.random() < 0.2:
        return rng.choice(["50%", "half", "", None, "nan", "inf", "-inf", "1e", "0..5", "0,5", []]), None
    x = rng.choice([rng.random(), rng.uniform(-6, 6), 0.0, 1.0, -0.0, 1.0000001, -1e-9])
    raw = rng.choice([x, repr(x), f"  {x!r}	", f"{x:.3f}"])
    number = raw if isinstance(raw, float) else float(raw)
    return raw, number if 0.0 <= number <= 1.0 else None


def test_a_share_is_its_number_when_zero_to_one_and_refused_otherwise():
    """Refused rather than clamped: "50%" clamped to 1.0 would silently grant
    a full allowance the owner never meant to give."""
    P.matches_reference(lambda case: quota.clamp_share(case[0]), lambda case: case[1], _share_texts)


def _policies(rng):
    ids = list(range(1, 8))
    share = lambda: round(rng.random(), 2)  # noqa: E731
    policy = quota.QuotaPolicy(
        default_share=share(),
        role_shares={r: share() for r in rng.sample(ids, rng.randint(0, 4))},
        user_shares={u: share() for u in rng.sample(ids, rng.randint(0, 3))},
    )
    member = (rng.choice(ids + [None]), tuple(rng.sample(ids, rng.randint(0, 4))), rng.random() < 0.15)
    return policy, member


def _share_by_the_rules(case):
    """The module docstring's resolution order, read as a list of rules."""
    policy, (user, roles, owner) = case
    rules = [
        (owner, lambda: quota.FULL_SHARE),                              # the owner pays for the bot
        (user in policy.user_shares, lambda: policy.user_shares[user]),  # a manual share
        (any(r in policy.role_shares for r in roles),                  # roles add up, so the best wins
         lambda: max(policy.role_shares[r] for r in roles if r in policy.role_shares)),
        (True, lambda: policy.default_share),
    ]
    return next(get() for applies, get in rules if applies)


def test_every_member_gets_the_share_the_resolution_order_gives():
    P.matches_reference(lambda case: quota.resolve_share(case[0], *case[1]), _share_by_the_rules, _policies)


def _scalings(rng):
    return round(rng.random(), 3), rng.randint(0, 200), rng.randint(1, 10)


def test_a_scaled_knob_is_its_share_of_the_value_but_never_below_the_floor():
    def expected(case):
        share, value, minimum = case
        return value if share >= 1.0 else max(minimum, round(value * share))

    P.matches_reference(lambda c: quota.Allowance(c[0]).scale(c[1], c[2]), expected, _scalings)


def test_more_share_never_buys_less():
    def pairs(rng):
        a, b = sorted((rng.random(), rng.random()))
        return a, b

    value = 137
    P.monotonic(lambda s: quota.Allowance(s).scale(value, 3), pairs)
    for name in quota.FEATURE_THRESHOLDS:
        P.monotonic(lambda s, name=name: quota.Allowance(s).permits(name), pairs)


def test_a_policy_survives_its_own_json():
    P.round_trip(quota.QuotaPolicy.to_dict, quota.QuotaPolicy.from_dict, lambda rng: _policies(rng)[0])


def test_any_stored_payload_reads_as_a_usable_policy():
    """Read on every command and at startup: junk costs the entry, never the bot."""
    junk = [None, "x", 3, 0.5, [], {}, "nan", -1, 2.0, True, "0.3", float("inf")]

    def payloads(rng):
        if rng.random() < 0.2:
            return rng.choice(junk)
        def shares():
            return {rng.choice(["1", "-2", "id", "", "9" * 30, "0x1"]): rng.choice(junk) for _ in range(rng.randint(0, 4))}
        return {k: rng.choice(junk + [shares()]) for k in
                rng.sample(["default_share", "role_shares", "user_shares", "other"], rng.randint(0, 4))}

    def read(payload):
        policy = quota.QuotaPolicy.from_dict(payload)
        shares = [policy.default_share, *policy.role_shares.values(), *policy.user_shares.values()]
        assert all(0.0 <= s <= 1.0 for s in shares), policy
        assert all(isinstance(k, int) for k in [*policy.role_shares, *policy.user_shares]), policy

    P.never_crashes(read, payloads)
