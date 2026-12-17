"""The job panel's Advanced menu, and the watcher's apply endpoint inside it.

Advanced used to open the thresholds modal directly; it now shows a small
ephemeral menu with that modal and this watcher's apply endpoint
(services.apply_endpoint): each watcher has its own address and key. The
panel's own check already limits clickers to the watcher's owner, the guild
owner and the bot's main user. Every reply is ephemeral, and addresses go in
code blocks so Discord neither previews nor fetches them.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import discord

from services import quick_tunnel
from services.apply_endpoint import ApplyEndpoints, EndpointStatus, endpoints

QUICK_TUNNEL_NOTE = (
    "-# Quick tunnel: HTTPS through Cloudflare's edge, your IP hidden, no open port. The hostname changes "
    "whenever the tunnel restarts (bot restart, New tunnel); the permanent address follows it, the direct one "
    "doesn't. "
    "No Cloudflare WAF or Access rules without an account and domain: the key is the lock, and an IP that "
    "guesses 8 wrong addresses in 10 minutes is locked out for 30.")
NAMED_TUNNEL_NOTE = (
    "-# Named tunnel: a fixed hostname on your own Cloudflare domain, kept up by the cloudflared service; "
    "it survives bot restarts and New tunnel. Cloudflare-side rules (WAF, Browser Integrity Check, Access) "
    "live in the dashboard. The key is the lock, and an IP that guesses 8 wrong addresses in 10 minutes is "
    "locked out for 30.")


def _tunnel_note() -> str:
    return NAMED_TUNNEL_NOTE if quick_tunnel.named_host(endpoints().base_dir) else QUICK_TUNNEL_NOTE


def describe(status: EndpointStatus, headline: str = "") -> str:
    if not status.enabled:
        state = ("**This watcher's apply endpoint is off.** Turn on gives it its own address, and from then "
                 "on every job this watcher posts is queued there too.")
    elif status.tunnel_up and status.permanent:
        state = (f"**Apply endpoint: up.** This watcher's permanent address for the applying agent (it follows "
                 f"the tunnel across restarts):\n```\n{status.permanent}\n```\n-# Direct, until the next restart: "
                 f"`{status.address}`")
    elif status.tunnel_up:
        state = f"**Apply endpoint: up.** This watcher's address for the applying agent:\n```\n{status.address}\n```"
    elif status.address:
        state = f"**Apply endpoint: local only.** {status.note}\n```\n{status.address}\n```"
    else:
        state = f"**Apply endpoint: {status.note}**"
    whose = f"-# Resumes and the kit come from the `{status.profile}` resume profile." if status.profile else ""
    return "\n".join(part for part in (headline, state, whose, _tunnel_note()) if part)


class EndpointView(discord.ui.View):
    def __init__(self, channel_id: int, allowed: Callable[[discord.Interaction], bool], profile: str,
                 eps: ApplyEndpoints | None = None) -> None:
        super().__init__(timeout=900)
        self.channel_id = channel_id
        self.profile = profile
        self.allowed = allowed
        self.eps = eps or endpoints()

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if self.allowed(interaction):
            return True
        await interaction.response.send_message("Only the menu owner can manage this endpoint.", ephemeral=True)
        return False

    async def _run(self, interaction: discord.Interaction, action: Callable[[], Awaitable[EndpointStatus]],
                   headline: str) -> None:
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            status = await action()
        except OSError as exc:
            await interaction.followup.send(f"Could not start the queue server: {exc}", ephemeral=True)
            return
        await interaction.followup.send(describe(status, headline), ephemeral=True, view=self)

    @discord.ui.button(label="Turn on", style=discord.ButtonStyle.success)
    async def turn_on(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        await self._run(interaction, lambda: self.eps.turn_on(self.channel_id, profile=self.profile),
                        "On: every job this watcher posts is queued here too; each resume is built when first opened.")

    @discord.ui.button(label="Regenerate key", style=discord.ButtonStyle.primary)
    async def regenerate(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        await self._run(interaction, lambda: self.eps.regenerate_key(self.channel_id),
                        "New key: this watcher's older addresses are dead; other watchers are untouched.")

    @discord.ui.button(label="New tunnel", style=discord.ButtonStyle.secondary)
    async def new_tunnel(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        await self._run(interaction, lambda: self.eps.turn_on(self.channel_id, fresh_tunnel=True, profile=self.profile),
                        "New tunnel: every watcher's address has a new hostname (keys unchanged)." if not quick_tunnel.named_host(self.eps.base_dir) else "Tunnel refreshed: the named tunnel keeps its fixed hostname (keys unchanged).")

    @discord.ui.button(label="Turn off", style=discord.ButtonStyle.danger)
    async def turn_off(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        await self._run(interaction, lambda: self.eps.turn_off(self.channel_id),
                        "Turned off; it stays off across restarts until Turn on.")


class AdvancedMenuView(discord.ui.View):
    """What the panel's Advanced button shows. `open_settings` sends the
    thresholds/exclusions modal as the response to the interaction it gets;
    `allowed` is the panel's own owner check, `profile` the panel owner's
    resume profile, which the watcher's queued postings get resumes from."""

    def __init__(self, open_settings: Callable[[discord.Interaction], Awaitable[None]], channel_id: int,
                 allowed: Callable[[discord.Interaction], bool], profile: str) -> None:
        super().__init__(timeout=600)
        self.profile = profile
        self.open_settings = open_settings
        self.channel_id = channel_id
        self.allowed = allowed

    @discord.ui.button(label="Thresholds & exclusions", style=discord.ButtonStyle.primary)
    async def settings(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        await self.open_settings(interaction)

    @discord.ui.button(label="Apply endpoint", style=discord.ButtonStyle.secondary)
    async def apply_endpoint(self, interaction: discord.Interaction, button: discord.ui.Button[Any]) -> None:
        await interaction.response.send_message(describe(endpoints().status(self.channel_id)), ephemeral=True,
                                                view=EndpointView(self.channel_id, self.allowed, self.profile))
