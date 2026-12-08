// The tool set, shared by the MCP server and the CLI: name, description,
// arguments, and the call. Output is compact text (fields one per line,
// everything else single-line JSON).
import { z } from "zod";
import * as b from "./browser.ts";
import type { Field } from "./page_scripts.ts";

export function fieldLine(f: Field): string {
  let line = `${f.ref} ${f.kind}${f.required ? " *" : ""} | ${f.label} | value=${JSON.stringify(f.value)}`;
  if (f.options?.length) line += ` | options: ${f.options.join(" / ")}`;
  if (f.accept) line += ` | accept=${f.accept}`;
  return line;
}

export function compact(result: unknown): string {
  if (typeof result === "string") return result;
  return JSON.stringify(result);
}

export interface Tool {
  name: string;
  description: string;
  args: Record<string, z.ZodType>;
  positional: string[];
  run: (a: Record<string, unknown>) => Promise<unknown>;
}

const str = (v: unknown, d = "") => (v === undefined || v === null ? d : String(v));
const int = (v: unknown, d: number) => (Number.isFinite(Number(v)) && v !== "" && v !== undefined ? Math.trunc(Number(v)) : d);
const bool = (v: unknown) => v === true || /^(true|1|yes)$/i.test(str(v));

const STATUSES = ["submitted", "needs_account", "needs_captcha", "needs_answer", "closed", "skipped", "failed"] as const;

export const TOOLS: Tool[] = [
  {
    name: "record_application",
    description: "Log the outcome of one application (one line per attempt in .netautomate/applications.jsonl). " +
      "status: submitted | needs_account (sign-in or account creation needed) | needs_captcha | needs_answer (a " +
      "question about.md can't answer truthfully; put the question in notes) | closed (posting gone) | skipped " +
      "(not a fit) | failed (tool or site problem; say what in notes). Always call it before moving on.",
    args: { url: z.string(), company: z.string(), title: z.string(), status: z.string(), notes: z.string().optional(),
      resume: z.string().optional() },
    positional: ["url", "status", "company", "title", "notes"],
    run: async (a) => {
      if (!(STATUSES as readonly string[]).includes(str(a.status))) throw new Error(`status must be one of ${STATUSES.join(", ")}`);
      return b.recordApplication({ url: str(a.url), company: str(a.company), title: str(a.title), status: str(a.status),
        notes: str(a.notes), resume: str(a.resume) });
    },
  },
  {
    name: "applications",
    description: "The application log, latest status per posting. `url` filters to one posting: check it before " +
      "applying so nothing gets applied to twice. `status` filters (e.g. needs_account).",
    args: { url: z.string().optional(), status: z.string().optional() }, positional: ["status", "url"],
    run: async (a) => b.applications(str(a.url), str(a.status)),
  },
  {
    name: "about_me",
    description: "The applicant's facts: contact, work eligibility, availability, demographics, education, " +
      "experience, skills. The one source for answering application questions; read it before filling a form.",
    args: {}, positional: [],
    run: async () => b.aboutMe(),
  },
  {
    name: "open_page",
    description: "Open a URL in the shared Chrome window (new_tab=true keeps the current tab). Returns url, title, " +
      "field count, required fields still empty, and whether a CAPTCHA shows.",
    args: { url: z.string(), new_tab: z.boolean().optional() }, positional: ["url", "new_tab"],
    run: async (a) => b.open(str(a.url), bool(a.new_tab)),
  },
  {
    name: "autofill",
    description: "Fill the current form with the autofill extension from about_me (contact, links, school, work " +
      "authorization, demographics, years of experience). Run it first on every form, then list_fields and " +
      "set_fields for whatever it left empty or got wrong.",
    args: {}, positional: [],
    run: async () => b.autofill(),
  },
  {
    name: "list_fields",
    description: "The current page's form fields, one per line: ref, kind (* = required), label, current value, " +
      "options. Refs (like f0_3) feed set_field/set_fields/upload_file/click and reset when the page changes; " +
      "call again after any click that changes the form.",
    args: {}, positional: [],
    run: async () => (await b.fields()).map(fieldLine).join("\n") || "(no form fields)",
  },
  {
    name: "set_field",
    description: "Set one field by ref. Text is typed; a select or radio/checkbox group picks the option whose " +
      "label matches `value` (checkbox groups take 'a; b'); a single checkbox takes true/false; a combobox types " +
      "and picks the matching suggestion (returns the suggestions if none match).",
    args: { ref: z.string(), value: z.string() }, positional: ["ref", "value"],
    run: async (a) => b.setField(str(a.ref), str(a.value)),
  },
  {
    name: "set_fields",
    description: "Set several fields in one call: `values` is a JSON object {ref: value}. Same rules as set_field; " +
      "returns each field's result or error.",
    args: { values: z.string() }, positional: ["values"],
    run: async (a) => {
      const values = JSON.parse(str(a.values, "{}")) as Record<string, string>;
      const results: Record<string, unknown> = {};
      for (const [ref, value] of Object.entries(values)) {
        try {
          results[ref] = await b.setField(ref, String(value));
        } catch (e) {
          results[ref] = { error: (e as Error).message };
        }
      }
      return results;
    },
  },
  {
    name: "upload_file",
    description: "Attach a local file (the resume PDF) to a file input: the one with `ref`, else the first whose " +
      "label mentions resume/CV.",
    args: { path: z.string(), ref: z.string().optional() }, positional: ["path", "ref"],
    run: async (a) => b.upload(str(a.path), str(a.ref)),
  },
  {
    name: "click",
    description: "Click a field ref, or the first button/link whose name contains `target` ('Apply', 'Next', " +
      "'Apply manually', 'Add another'). Follows a new tab if one opens. Returns the page summary.",
    args: { target: z.string() }, positional: ["target"],
    run: async (a) => b.click(str(a.target)),
  },
  {
    name: "press_key",
    description: "Press a key in the page (Enter, Escape, Tab, ArrowDown).",
    args: { key: z.string() }, positional: ["key"],
    run: async (a) => b.press(str(a.key)),
  },
  {
    name: "page_text",
    description: "Visible text of the page and its frames, capped at max_chars (default 4000): read the posting, " +
      "questions, errors, and confirmation messages.",
    args: { max_chars: z.number().optional() }, positional: ["max_chars"],
    run: async (a) => b.text(Math.max(200, Math.min(20000, int(a.max_chars, 4000)))),
  },
  {
    name: "submit_application",
    description: "Click the form's submit button unless a CAPTCHA shows. Returns whether a confirmation message " +
      "appeared, required fields still empty, and the page text. Check list_fields first.",
    args: {}, positional: [],
    run: async () => b.submit(),
  },
  {
    name: "captcha_check",
    description: "Whether a visible CAPTCHA challenge is on the page (only the person can solve it).",
    args: {}, positional: [],
    run: async () => b.captcha(),
  },
  {
    name: "tabs",
    description: "List open tabs; select=<index> makes that tab current.",
    args: { select: z.number().optional() }, positional: ["select"],
    run: async (a) => b.listTabs(int(a.select, -1)),
  },
  {
    name: "close_tab",
    description: "Close the current tab.",
    args: {}, positional: [],
    run: async () => b.closeTab(),
  },
  {
    name: "screenshot",
    description: "See the page: returns an image of the viewport (full_page=true for the whole page). With `path`, " +
      "saves a PNG there instead. Use it when the text tools don't explain what's on screen.",
    args: { full_page: z.boolean().optional(), path: z.string().optional() }, positional: ["path", "full_page"],
    run: async (a) => (str(a.path) ? b.screenshot(str(a.path)) : { image: await b.screenshotImage(bool(a.full_page)) }),
  },
  // -- general-purpose: for any page the form tools don't handle -------------
  {
    name: "snapshot",
    description: "The page's accessibility tree (iframes included) with refs like [ref=e12] on every element: " +
      "buttons, links, inputs, custom widgets, dialogs. Act on a ref with `act`. Use it when list_fields misses " +
      "something, on multi-step wizards, custom dropdowns, cookie banners and modals.",
    args: { max_chars: z.number().optional() }, positional: ["max_chars"],
    run: async (a) => b.snapshot(Math.max(500, Math.min(40000, int(a.max_chars, 12000)))),
  },
  {
    name: "act",
    description: "Do one action on a target. target: an aria ref from snapshot (e12), a field ref (f0_3), or a " +
      "Playwright selector (CSS 'button.submit', 'text=Next', 'role=button[name=/continue/i]', 'xpath=//input[1]', " +
      "'#frame >> internal:control=enter-frame >> input'). action: click, dblclick, right_click, fill, type (key by " +
      "key, for inputs that ignore fill), press (value = key, e.g. Enter, ArrowDown), select (value = option label " +
      "or value), check, uncheck, hover, focus, clear, scroll_into_view, upload (value = file path), drag_to " +
      "(value = another target).",
    args: { target: z.string(), action: z.string(), value: z.string().optional() },
    positional: ["target", "action", "value"],
    run: async (a) => b.act(str(a.target), str(a.action), str(a.value)),
  },
  {
    name: "evaluate",
    description: "Run JavaScript in the page to inspect or work around it: an expression ('document.title') or a " +
      "function body with `return`. `frame` is an index from list_frames (0 = top). Result returned as JSON. Use it " +
      "to examine the DOM when a tool breaks, find hidden inputs, read a widget's state, or dispatch events.",
    args: { script: z.string(), frame: z.number().optional(), max_chars: z.number().optional() },
    positional: ["script", "frame"],
    run: async (a) => b.evaluate(str(a.script), int(a.frame, 0), Math.max(200, Math.min(40000, int(a.max_chars, 6000)))),
  },
  {
    name: "html",
    description: "outerHTML of a target (aria ref, field ref or selector; default body), capped at max_chars.",
    args: { target: z.string().optional(), max_chars: z.number().optional() }, positional: ["target", "max_chars"],
    run: async (a) => b.html(str(a.target, "body") || "body", Math.max(200, Math.min(40000, int(a.max_chars, 6000)))),
  },
  {
    name: "list_frames",
    description: "The page's frames (index, name, url): embedded application forms often live in an iframe.",
    args: {}, positional: [],
    run: async () => b.listFrames(),
  },
  {
    name: "mouse",
    description: "Mouse at viewport coordinates (from a screenshot): action click (default), dblclick, right_click, move.",
    args: { x: z.number(), y: z.number(), action: z.string().optional() }, positional: ["x", "y", "action"],
    run: async (a) => b.mouse(int(a.x, 0), int(a.y, 0), str(a.action, "click") || "click"),
  },
  {
    name: "scroll",
    description: "Scroll with the mouse wheel by dx, dy pixels (default down 600), over `target` if given.",
    args: { dx: z.number().optional(), dy: z.number().optional(), target: z.string().optional() },
    positional: ["dy", "dx", "target"],
    run: async (a) => b.scroll(int(a.dx, 0), int(a.dy, 600), str(a.target)),
  },
  {
    name: "type_text",
    description: "Type text into whatever has focus, key by key; then press `submit_key` if given (Enter, Tab).",
    args: { text: z.string(), submit_key: z.string().optional() }, positional: ["text", "submit_key"],
    run: async (a) => b.typeText(str(a.text), str(a.submit_key)),
  },
  {
    name: "wait",
    description: "Wait `ms` milliseconds, or until `for_text` is visible (up to timeout_ms, default 15000).",
    args: { ms: z.number().optional(), for_text: z.string().optional(), timeout_ms: z.number().optional() },
    positional: ["ms", "for_text"],
    run: async (a) => b.wait(int(a.ms, 1000), str(a.for_text), int(a.timeout_ms, 15000)),
  },
  {
    name: "navigate",
    description: "Go back, forward, or reload the current tab: direction = back | forward | reload.",
    args: { direction: z.string() }, positional: ["direction"],
    run: async (a) => b.navigate(str(a.direction)),
  },
];
