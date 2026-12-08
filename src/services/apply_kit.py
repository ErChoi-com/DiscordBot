"""The apply queue's self-tailoring routes: the applying agent rewrites the
resume itself and the bot only compiles and checks it.

The bot's own per-posting build (apply_endpoint.build_resume) is an LLM
rewrite of one to three minutes, one at a time, so an agent working several
postings waited in line. Here the agent does the rewrite and the bot does what
it does in seconds and the agent cannot: compile with the profile's template
and fonts, and lint the result (services.resumes.tex_lint).

    GET  /q/<k>/kit                 template and rules, plus how to use them (JSON)
    POST /q/<k>/lint/<id>           body: the tailored .tex; answers the lint report (JSON)
    GET  /q/<k>/lint/<id>.pdf       the last compile of that posting's tailored .tex

The .tex is the raw body (text/plain). A form-encoded body with the .tex in
field "tex" is read too, so curl --data-urlencode tex@file.tex works if an
edge ever refuses a raw body (the old quick tunnel's did, 403, 2026-12-03).
There is no HTML: the agent works with curl.

A clean report makes that PDF the posting's resume (/q/<k>/resume/<id>.pdf),
so the bot never builds one for it.
"""
from __future__ import annotations

import asyncio
import shutil
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import web

from services.apply_queue import HEADERS, QueueStore, request_store
from services.resumes import standalone_build

#: Runs a blocking call off the loop: (fn, *args) -> its result.
Runner = Callable[..., Awaitable[Any]]

FORM_TYPES = ("application/x-www-form-urlencoded", "multipart/form-data")

HOW = (
    "Tailor the resume yourself, then let the queue check it. 1) Rewrite template_tex for the posting, following "
    "rules, working from template_tex (the canonical resume) and rules only: do not add experience, employers, "
    "dates or claims that are not already in template_tex. Keep the preamble and "
    "\\item structure. 2) POST the whole .tex as the request body (Content-Type: text/plain) to "
    "{base}/lint/<posting id>. The reply is JSON: ok, problems, pages, fill, fill_target, pdf, resume. "
    "3) While ok is false, fix every problem listed and POST again. 4) When ok is true, upload the PDF at "
    "'resume' (the posting's resume link now serves your version). The page must be one page, filled to "
    "fill_target. Compiling takes about 10 seconds."
)


class ApplyKit:
    def __init__(self, run: Runner) -> None:
        self._run = run

    @staticmethod
    def _base(request: web.Request) -> str:
        return f"/q/{request.match_info.get('token', '')}"

    @staticmethod
    def _profile(store: QueueStore) -> str:
        profile = store.profile()
        if not profile:
            raise web.HTTPConflict(text="this watcher's endpoint has no resume profile; turn it on again from its panel")
        return profile

    @staticmethod
    def _item(request: web.Request, store: QueueStore) -> dict[str, Any]:
        item = store.get(request.match_info.get("job_id", ""))  # a queued id, never a path from the URL
        if item is None:
            raise web.HTTPNotFound()
        return item

    async def kit(self, request: web.Request) -> web.Response:
        profile = self._profile(request_store(request))
        kit = await asyncio.to_thread(standalone_build.resume_kit, profile)
        return web.json_response({"how": HOW.format(base=self._base(request)), **kit}, headers=HEADERS)

    async def _check(self, request: web.Request, store: QueueStore, item: dict[str, Any], latex: str) -> dict[str, Any]:
        """Compile and lint *latex*; keep the draft, and make a clean one the posting's resume."""
        report = await self._run(standalone_build.lint, self._profile(store), latex, str(item.get("title") or ""))
        base, job_id = self._base(request), item["id"]
        reply = {**report.as_json(), "pdf": None, "resume": None}
        if report.pdf:
            folder = store.root / "builds" / job_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "tailored.tex").write_text(latex, encoding="utf-8")
            (folder / "tailored.pdf").write_bytes(report.pdf)
            reply["pdf"] = f"{base}/lint/{job_id}.pdf"
            if report.ok:
                target = store.resume_path(job_id)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / "tailored.pdf", target)
                name = standalone_build.resume_file_name(store.profile())
                await asyncio.to_thread(store.update, job_id, resume_name=name, tailored_by="agent")
                reply["resume"] = f"{base}/resume/{job_id}.pdf"
        return reply

    async def lint(self, request: web.Request) -> web.Response:
        store = request_store(request)
        item = self._item(request, store)
        from_form = request.content_type in FORM_TYPES
        latex = str((await request.post()).get("tex") or "") if from_form else await request.text()
        if "\\begin{document}" not in latex:
            raise web.HTTPBadRequest(text="send the whole .tex document (it has no \\begin{document})")
        return web.json_response(await self._check(request, store, item, latex), headers=HEADERS)

    async def preview(self, request: web.Request) -> web.StreamResponse:
        store = request_store(request)
        item = store.get(request.match_info.get("job_id", ""))  # a queued id, never a path from the URL
        path = store.root / "builds" / str(item["id"]) / "tailored.pdf" if item else None
        if path is None or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={**HEADERS, "Content-Type": "application/pdf"})


def routes(kit: ApplyKit) -> list[web.RouteDef]:
    return [web.get("/q/{token}/kit", kit.kit), web.post("/q/{token}/lint/{job_id}", kit.lint),
            web.get("/q/{token}/lint/{job_id}.pdf", kit.preview)]
