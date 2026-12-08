// One visible Chrome window, shared by every caller (MCP server, CLI).
//
// Chrome runs detached on its own profile (.netautomate/chrome) with a
// DevTools port; each process connects over CDP and keeps the connection,
// so the window outlives any one caller. The "current tab" is remembered by
// CDP target id in .netautomate/current.json so separate processes agree.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { chromium, type Browser, type BrowserContext, type Frame, type Locator, type Page } from "playwright-core";
import { collectFields, pickOption, type Field } from "./page_scripts.ts";

export const ROOT = path.resolve(import.meta.dirname, "..", "..");
export const STATE = path.join(ROOT, ".netautomate");
const PORT = Number(process.env.NETAUTOMATE_CDP_PORT ?? 9335);
// Chromium, not branded Chrome: Chrome 137+ ignores --load-extension, which
// the autofill extension needs. Playwright's newest Chromium build, else Chrome.
function findChrome(): string {
  if (process.env.NETAUTOMATE_CHROME) return process.env.NETAUTOMATE_CHROME;
  const store = path.join(process.env.LOCALAPPDATA ?? "", "ms-playwright");
  const builds = fs.existsSync(store)
    ? fs.readdirSync(store).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.split("-")[1]) - Number(a.split("-")[1]))
    : [];
  for (const build of builds) {
    const exe = path.join(store, build, "chrome-win64", "chrome.exe");
    if (fs.existsSync(exe)) return exe;
  }
  return "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
}
const CHROME = findChrome();
const CURRENT = path.join(STATE, "current.json");

const CAPTCHA_FRAMES = ["recaptcha/api2/bframe", "recaptcha/enterprise/bframe", "recaptcha/api2/anchor",
  "recaptcha/enterprise/anchor", "hcaptcha.com/captcha", "challenges.cloudflare.com"];
const CONFIRMATION = /thank you|thanks for applying|application (?:has been )?(?:received|submitted)|we(?:'ve| have) received your application|successfully submitted|application complete/i;
const SUBMIT_NAME = /^\s*(submit( application)?|send application|apply( now)?|complete application|finish)\s*$/i;

let browser: Browser | null = null;

const EXTENSION_SRC = path.join(ROOT, "autofill_extension");
const EXTENSION = path.join(STATE, "extension");

// The autofill extension, copied with access to every site: its fill hook
// runs without a toolbar click, so it can only reach hosts the manifest lists.
function prepareExtension(): string {
  fs.rmSync(EXTENSION, { recursive: true, force: true });
  fs.cpSync(EXTENSION_SRC, EXTENSION, { recursive: true, filter: (src) => !/[\\/](tests|__pycache__)([\\/]|$)/.test(src) });
  const manifestPath = path.join(EXTENSION, "manifest.json");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  manifest.host_permissions = ["<all_urls>"];
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));
  return EXTENSION;
}

// The autofill block in about_me.md: the same file the agent answers from.
function autofillProfile(): Record<string, unknown> {
  const match = /```json autofill\s*\n([\s\S]*?)\n```/.exec(aboutMe());
  if (!match) throw new Error("about_me.md has no ```json autofill block");
  return JSON.parse(match[1]);
}

// The extension's service worker, woken if Chrome put it to sleep, with the
// profile from about_me.md written to its storage (every call: edits apply).
async function extensionWorker(ctx: BrowserContext) {
  const find = () => ctx.serviceWorkers().find((w) => w.url().endsWith("/background/service_worker.js"));
  let worker = find();
  if (!worker) {
    const id = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json() as { url: string }[])
      .map((t) => /^chrome-extension:\/\/([a-p]{32})\/background\/service_worker\.js/.exec(t.url)?.[1]).find(Boolean)
      ?? (fs.existsSync(path.join(STATE, "extension_id")) ? fs.readFileSync(path.join(STATE, "extension_id"), "utf8").trim() : "");
    if (!id) throw new Error("autofill extension not loaded in the netautomate Chrome window (close that window and retry)");
    const waker = await ctx.newPage();
    await waker.goto(`chrome-extension://${id}/options/options.html`).catch(() => undefined);
    worker = find() ?? (await ctx.waitForEvent("serviceworker", { timeout: 10000 }));
    await waker.close();
  }
  fs.writeFileSync(path.join(STATE, "extension_id"), worker.url().split("/")[2]);
  await worker.evaluate((p: Record<string, unknown>) => (globalThis as unknown as { chrome: any }).chrome.storage.local.set({
    af_profiles: { [String(p.profile_id)]: p }, af_active_profile_id: p.profile_id,
  }), autofillProfile());
  return worker;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function cdpUp(): Promise<boolean> {
  try {
    return (await fetch(`http://127.0.0.1:${PORT}/json/version`, { signal: AbortSignal.timeout(1500) })).ok;
  } catch {
    return false;
  }
}

async function context(): Promise<BrowserContext> {
  if (!browser?.isConnected()) {
    if (!(await cdpUp())) {
      const profile = path.join(STATE, "chrome");
      fs.mkdirSync(profile, { recursive: true });
      spawn(CHROME, [`--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, "--no-first-run",
        "--no-default-browser-check", "--disable-features=Translate", `--load-extension=${prepareExtension()}`,
        "about:blank"],
      { detached: true, stdio: "ignore", windowsHide: false }).unref();
      for (let i = 0; i < 60 && !(await cdpUp()); i++) await sleep(500);
      if (!(await cdpUp())) throw new Error(`Chrome did not open its DevTools port ${PORT} (${CHROME})`);
    }
    browser = await chromium.connectOverCDP(`http://127.0.0.1:${PORT}`);
  }
  return browser.contexts()[0];
}

async function targetId(page: Page): Promise<string> {
  const session = await page.context().newCDPSession(page);
  try {
    const info = (await session.send("Target.getTargetInfo")) as { targetInfo: { targetId: string } };
    return info.targetInfo.targetId;
  } finally {
    await session.detach().catch(() => undefined);
  }
}

async function remember(page: Page): Promise<void> {
  fs.mkdirSync(STATE, { recursive: true });
  fs.writeFileSync(CURRENT, JSON.stringify({ target: await targetId(page) }));
}

function tabs(ctx: BrowserContext): Page[] {
  return ctx.pages().filter((p) => !/^(devtools|chrome-extension):/.test(p.url()));
}

async function page(): Promise<Page> {
  const ctx = await context();
  const open = tabs(ctx);
  let saved = "";
  try {
    saved = JSON.parse(fs.readFileSync(CURRENT, "utf8")).target ?? "";
  } catch { /* first run */ }
  for (const p of open) if (saved && (await targetId(p)) === saved) return p;
  const fallback = open.at(-1) ?? (await ctx.newPage());
  await remember(fallback);
  return fallback;
}

function frames(p: Page): Frame[] {
  return p.frames().filter((f) => !f.isDetached());
}

async function settle(p: Page): Promise<void> {
  await p.waitForLoadState("domcontentloaded", { timeout: 15000 }).catch(() => undefined);
  await p.waitForLoadState("networkidle", { timeout: 6000 }).catch(() => undefined);
}

async function locate(p: Page, ref: string): Promise<Locator> {
  const match = /^f(\d+)_(\d+)$/.exec(ref.trim());
  if (!match) throw new Error(`bad ref ${JSON.stringify(ref)}: use a ref from list_fields, like f0_3`);
  const frame = frames(p)[Number(match[1])];
  if (!frame) throw new Error(`frame of ${ref} is gone; call list_fields again`);
  const locator = frame.locator(`[data-na-ref="${ref.trim()}"]`);
  if ((await locator.count()) === 0) throw new Error(`ref ${ref} is not on the page any more; call list_fields again`);
  return locator;
}

export async function fields(): Promise<Field[]> {
  const p = await page();
  const out: Field[] = [];
  for (const [i, frame] of frames(p).entries()) {
    try {
      out.push(...(await frame.evaluate(collectFields, `f${i}_`)));
    } catch { /* frame navigating or cross-origin and not ready */ }
  }
  return out;
}

export async function captcha(): Promise<{ captcha: boolean; where?: string }> {
  const p = await page();
  for (const frame of frames(p)) {
    if (!CAPTCHA_FRAMES.some((mark) => frame.url().includes(mark))) continue;
    const box = await (await frame.frameElement().catch(() => null))?.boundingBox().catch(() => null);
    if (box && box.width > 30 && box.height > 30) return { captcha: true, where: frame.url().split("?")[0] };
  }
  return { captcha: false };
}

export async function summary() {
  const p = await page();
  const all = await fields();
  return {
    url: p.url(), title: await p.title().catch(() => ""), fields: all.length,
    required_empty: all.filter((f) => f.required && !f.value).map((f) => `${f.ref} ${f.label.slice(0, 60)}`),
    captcha: (await captcha()).captcha,
  };
}

export async function open(url: string, newTab = false) {
  const ctx = await context();
  let p = await page();
  if (newTab) {
    p = await ctx.newPage();
    await remember(p);
  }
  await p.bringToFront();
  await p.goto(url, { waitUntil: "domcontentloaded", timeout: 45000 });
  await settle(p);
  return summary();
}

export async function listTabs(select = -1) {
  const ctx = await context();
  const open = tabs(ctx);
  if (select >= 0 && select < open.length) {
    await remember(open[select]);
    await open[select].bringToFront();
  }
  const current = await page();
  return open.map((p, index) => ({ index, url: p.url(), current: p === current }));
}

export async function closeTab() {
  const p = await page();
  await p.close();
  fs.rmSync(CURRENT, { force: true });
  return listTabs();
}

const norm = (t: string) => t.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

function bestOption(texts: string[], value: string): number {
  const w = norm(value);
  let pick = texts.findIndex((t) => norm(t) === w);
  if (pick < 0) pick = texts.findIndex((t) => norm(t).startsWith(w));
  if (pick < 0) {
    const hits = texts.map((t, i) => [norm(t), i] as const).filter(([t]) => t.includes(w) || (t.length > 1 && w.includes(t)));
    if (hits.length === 1) pick = hits[0][1];
  }
  return pick;
}

// Open the list and match without typing first (typing filters: "0-1"
// hides "0-1 years"); type only when the open list has no match, which is
// what async lookups (cities, schools) need.
async function setCombobox(p: Page, element: Locator, value: string) {
  const options = p.locator("[role=option]:visible");
  await element.click();
  await p.waitForTimeout(500);
  let texts = (await options.allInnerTexts()).map((t) => t.trim());
  const unfiltered = texts;
  let pick = bestOption(texts, value);
  if (pick < 0 && (await element.evaluate((e) => e.tagName === "INPUT"))) {
    await element.fill(value);
    await p.waitForTimeout(1500);
    texts = (await options.allInnerTexts()).map((t) => t.trim());
    pick = bestOption(texts, value);
    if (pick < 0 && texts.length === 1) pick = 0;
  }
  if (pick < 0) {
    const shown = (texts.length ? texts : unfiltered).slice(0, 40);
    if (await element.evaluate((e) => e.tagName === "INPUT")) await element.fill("");
    await p.keyboard.press("Escape");
    return { error: `no single suggestion matches ${JSON.stringify(value)}; pass one of these exactly`, options: shown };
  }
  await options.nth(pick).click();
  return { picked: texts[pick] };
}

export async function setField(ref: string, value: string) {
  const p = await page();
  const locator = await locate(p, ref);
  const first = locator.first();
  const tag = await first.evaluate((e) => e.tagName.toLowerCase());
  const type = ((await first.getAttribute("type")) ?? tag).toLowerCase();
  const role = (await first.getAttribute("role")) ?? "";
  const group = (await locator.count()) > 1;
  if (tag === "select") {
    const index = await first.evaluate((e, want) => {
      const n = (t: string | null) => (t ?? "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
      const opts = [...(e as HTMLSelectElement).options];
      let i = opts.findIndex((o) => n(o.textContent) === n(want));
      if (i < 0) {
        const hits = opts.map((o, k) => [n(o.textContent), k] as const).filter(([t]) => t.includes(n(want)));
        if (hits.length === 1) i = hits[0][1];
      }
      return i;
    }, value);
    if (index < 0) throw new Error(`no single option matches ${JSON.stringify(value)}; see list_fields options`);
    await first.selectOption({ index });
  } else if (type === "radio" || (type === "checkbox" && group)) {
    const wanted = type === "checkbox" ? value.split(";").map((v) => v.trim()).filter(Boolean) : [value];
    for (const want of wanted) {
      const index = await locator.evaluateAll(pickOption, want);
      if (index < 0) throw new Error(`no single option matches ${JSON.stringify(want)}; see list_fields options`);
      await locator.nth(index).check({ force: true });
    }
  } else if (type === "checkbox") {
    if (/^(true|yes|1|checked|on)$/i.test(value.trim())) await first.check({ force: true });
    else await first.uncheck({ force: true });
  } else if (type === "file") {
    await first.setInputFiles(value);
  } else if (role === "combobox" || (await first.getAttribute("aria-autocomplete"))) {
    return { ref, ...(await setCombobox(p, first, value)) };
  } else {
    await first.fill(value);
  }
  const now = (await fields()).find((f) => f.ref === ref);
  return { ref, now: now?.value ?? "" };
}

export async function upload(file: string, ref = "") {
  if (!fs.existsSync(file)) throw new Error(`no file at ${file}`);
  const p = await page();
  if (ref) {
    await (await locate(p, ref)).first().setInputFiles(file);
    return { uploaded: path.basename(file), ref };
  }
  const inputs = (await fields()).filter((f) => f.kind === "file");
  if (!inputs.length) throw new Error("no file input on the page (an 'Attach' button may need clicking first)");
  const target = inputs.find((f) => /resume|cv/i.test(f.label)) ?? inputs[0];
  await (await locate(p, target.ref)).first().setInputFiles(file);
  return { uploaded: path.basename(file), ref: target.ref, label: target.label };
}

export async function click(target: string) {
  const p = await page();
  const before = tabs(p.context()).length;
  if (/^f\d+_\d+$/.test(target.trim())) {
    await (await locate(p, target)).first().click();
  } else {
    const name = new RegExp(target.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "i");
    let done = false;
    for (const frame of frames(p)) {
      for (const role of ["button", "link"] as const) {
        const hit = frame.getByRole(role, { name });
        if (!done && (await hit.count())) {
          await hit.first().click();
          done = true;
        }
      }
    }
    if (!done) {
      const hit = p.getByText(name);
      if (!(await hit.count())) throw new Error(`nothing named ${JSON.stringify(target)} to click`);
      await hit.first().click();
    }
  }
  await p.waitForTimeout(800);
  const after = tabs(p.context());
  if (after.length > before) {
    await remember(after.at(-1)!);
    await after.at(-1)!.bringToFront();
  }
  await settle(await page());
  return { clicked: target, new_tab: after.length > before, ...(await summary()) };
}

export async function press(key: string) {
  const p = await page();
  await p.keyboard.press(key);
  await p.waitForTimeout(400);
  return { pressed: key };
}

export async function text(maxChars = 4000) {
  const p = await page();
  const parts: string[] = [];
  for (const frame of frames(p)) {
    const body = await frame.locator("body").innerText({ timeout: 3000 }).catch(() => "");
    if (body.trim()) parts.push(body.trim());
  }
  const all = parts.join("\n\n").replace(/\n{3,}/g, "\n\n");
  return { url: p.url(), text: all.slice(0, maxChars), truncated: all.length > maxChars };
}

export async function screenshot(file: string) {
  const p = await page();
  await p.screenshot({ path: file, fullPage: true });
  return { saved: file };
}

export async function submit() {
  if ((await captcha()).captcha) {
    return { submitted: false, reason: "a CAPTCHA is showing: the person must complete it in the Chrome window" };
  }
  const p = await page();
  let button: Locator | null = null;
  for (const frame of frames(p)) {
    for (const candidate of [frame.locator("button[type=submit]:visible, input[type=submit]:visible"),
      frame.getByRole("button", { name: SUBMIT_NAME })]) {
      if (!button && (await candidate.count())) button = candidate.last();
    }
  }
  if (!button) return { submitted: false, reason: "no submit button found; use click with its text" };
  const before = p.url();
  await button.click();
  await p.waitForTimeout(4000);
  await settle(p);
  const body = (await text(3000)).text;
  const empty = (await fields()).filter((f) => f.required && !f.value).map((f) => `${f.ref} ${f.label.slice(0, 60)}`);
  return {
    clicked: true, url_changed: p.url() !== before, confirmation: CONFIRMATION.test(body),
    captcha: (await captcha()).captcha, required_empty: empty.slice(0, 15), page_text: body.slice(0, 1500),
  };
}

// Fill the current tab with the autofill extension (contact, links, school,
// work authorization, demographics, derived answers). Returns its summary and
// what is still empty afterwards.
export async function autofill() {
  const ctx = await context();
  const p = await page();
  const worker = await extensionWorker(ctx);
  await p.bringToFront();
  const result = await worker.evaluate("self.__afFillActiveTab()");
  await p.waitForTimeout(500);
  return { autofill: result, after: await summary() };
}

// -- general-purpose tools: any page, when the form tools fall short ---------

export async function snapshot(maxChars = 12000) {
  const p = await page();
  const tree = await p.ariaSnapshot({ mode: "ai" });
  return `url: ${p.url()}\n${tree.slice(0, maxChars)}${tree.length > maxChars ? "\n... (truncated)" : ""}`;
}

// A target is an aria ref from snapshot (e12), a field ref from list_fields
// (f0_3), or any Playwright selector: CSS, "text=Apply", "role=button[name=/next/i]",
// "xpath=//button", "#id >> nth=1", "iframe#x >> internal:control=enter-frame >> input".
async function resolve(p: Page, target: string): Promise<Locator> {
  const t = target.trim();
  if (/^e\d+$/.test(t) || /^f\d+e\d+$/.test(t)) {
    // Refs live in the snapshotting connection; a new process (CLI) re-takes
    // the snapshot, which numbers an unchanged page the same way.
    const byRef = p.locator(`aria-ref=${t}`);
    if ((await byRef.count().catch(() => 0)) === 0) await p.ariaSnapshot({ mode: "ai" });
    return byRef;
  }
  if (/^f\d+_\d+$/.test(t)) return (await locate(p, t)).first();
  return p.locator(t).first();
}

const ACTIONS = ["click", "dblclick", "right_click", "fill", "type", "press", "select", "check", "uncheck", "hover",
  "focus", "clear", "scroll_into_view", "upload", "drag_to"] as const;
export type Action = typeof ACTIONS[number];

export async function act(target: string, action: string, value = "") {
  if (!(ACTIONS as readonly string[]).includes(action)) throw new Error(`action must be one of ${ACTIONS.join(", ")}`);
  const p = await page();
  const before = tabs(p.context()).length;
  const el = await resolve(p, target);
  const timeout = 10000;
  switch (action as Action) {
    case "click": await el.click({ timeout }); break;
    case "dblclick": await el.dblclick({ timeout }); break;
    case "right_click": await el.click({ button: "right", timeout }); break;
    case "fill": await el.fill(value, { timeout }); break;
    case "type": await el.pressSequentially(value, { delay: 40, timeout }); break;
    case "press": await el.press(value, { timeout }); break;
    case "select": {
      try {
        await el.selectOption({ label: value }, { timeout });
      } catch {
        await el.selectOption(value, { timeout });
      }
      break;
    }
    case "check": await el.check({ force: true, timeout }); break;
    case "uncheck": await el.uncheck({ force: true, timeout }); break;
    case "hover": await el.hover({ timeout }); break;
    case "focus": await el.focus({ timeout }); break;
    case "clear": await el.clear({ timeout }); break;
    case "scroll_into_view": await el.scrollIntoViewIfNeeded({ timeout }); break;
    case "upload": await el.setInputFiles(value, { timeout }); break;
    case "drag_to": await el.dragTo(await resolve(p, value), { timeout }); break;
  }
  await p.waitForTimeout(500);
  const after = tabs(p.context());
  if (after.length > before) {
    await remember(after.at(-1)!);
    await after.at(-1)!.bringToFront();
  }
  return { done: `${action} ${target}`, new_tab: after.length > before, url: (await page()).url() };
}

// Run JavaScript in the page (or frame `frame` from list_frames): an
// expression, or a function body using `return`. The result comes back as JSON.
export async function evaluate(script: string, frame = 0, maxChars = 6000) {
  const p = await page();
  const target = frames(p)[frame];
  if (!target) throw new Error(`no frame ${frame}; see list_frames`);
  const body = /\breturn\b/.test(script) ? script : `return (${script});`;
  const result = await target.evaluate(`(async () => { ${body} })()`);
  const json = JSON.stringify(result, null, 0) ?? "undefined";
  return json.length > maxChars ? `${json.slice(0, maxChars)}... (truncated, ${json.length} chars)` : json;
}

export async function listFrames() {
  const p = await page();
  return frames(p).map((f, index) => ({ index, name: f.name(), url: f.url().slice(0, 200) }));
}

export async function html(target = "body", maxChars = 6000) {
  const p = await page();
  const out = await (await resolve(p, target)).evaluate((e) => e.outerHTML, undefined, { timeout: 10000 });
  return out.length > maxChars ? `${out.slice(0, maxChars)}... (truncated, ${out.length} chars)` : out;
}

export async function mouse(x: number, y: number, action = "click") {
  const p = await page();
  if (action === "move") await p.mouse.move(x, y);
  else if (action === "dblclick") await p.mouse.dblclick(x, y);
  else await p.mouse.click(x, y, { button: action === "right_click" ? "right" : "left" });
  await p.waitForTimeout(400);
  return { [action]: [x, y], url: p.url() };
}

export async function scroll(dx = 0, dy = 600, target = "") {
  const p = await page();
  if (target) await (await resolve(p, target)).hover();
  await p.mouse.wheel(dx, dy);
  await p.waitForTimeout(400);
  return { scrolled: [dx, dy] };
}

export async function typeText(textValue: string, submitKey = "") {
  const p = await page();
  await p.keyboard.type(textValue, { delay: 30 });
  if (submitKey) await p.keyboard.press(submitKey);
  return { typed: textValue.length, pressed: submitKey || undefined };
}

export async function wait(ms = 1000, forText = "", timeoutMs = 15000) {
  const p = await page();
  if (forText) {
    await p.getByText(forText, { exact: false }).first().waitFor({ state: "visible", timeout: timeoutMs });
    return { seen: forText };
  }
  await p.waitForTimeout(Math.min(ms, 30000));
  return { waited: ms };
}

export async function navigate(direction: string) {
  const p = await page();
  if (direction === "back") await p.goBack({ waitUntil: "domcontentloaded" });
  else if (direction === "forward") await p.goForward({ waitUntil: "domcontentloaded" });
  else await p.reload({ waitUntil: "domcontentloaded" });
  await settle(p);
  return summary();
}

export async function screenshotImage(fullPage = false): Promise<{ base64: string; url: string }> {
  const p = await page();
  const shot = await p.screenshot({ fullPage, type: "jpeg", quality: 60 });
  return { base64: shot.toString("base64"), url: p.url() };
}

// -- the application log -------------------------------------------------------

const LOG = path.join(STATE, "applications.jsonl");

export interface ApplicationRecord {
  url: string; company: string; title: string; status: string; notes: string; resume: string; at?: string;
}

const urlKey = (u: string) => u.trim().replace(/[?#].*$/, "").replace(/\/(apply|application)\/?$/, "").replace(/\/$/, "").toLowerCase();

export function recordApplication(rec: ApplicationRecord) {
  fs.mkdirSync(STATE, { recursive: true });
  const line = { ...rec, at: new Date().toISOString() };
  fs.appendFileSync(LOG, JSON.stringify(line) + "\n");
  return { logged: line };
}

export function applications(url = "", status = "") {
  const latest = new Map<string, ApplicationRecord>();
  if (fs.existsSync(LOG)) {
    for (const raw of fs.readFileSync(LOG, "utf8").split("\n")) {
      if (!raw.trim()) continue;
      try {
        const rec = JSON.parse(raw) as ApplicationRecord;
        latest.set(urlKey(rec.url), rec);
      } catch { /* a torn line from a crash */ }
    }
  }
  let rows = [...latest.values()];
  if (url) rows = rows.filter((r) => urlKey(r.url) === urlKey(url));
  if (status) rows = rows.filter((r) => r.status === status);
  return rows.length ? rows : url ? `no record for ${url}: not applied yet` : "no applications logged";
}

export function aboutMe(): string {
  return fs.readFileSync(path.join(STATE, "about_me.md"), "utf8");
}

export async function disconnect(): Promise<void> {
  // Drops this process's CDP connection; the Chrome window stays open.
  browser = null;
}
