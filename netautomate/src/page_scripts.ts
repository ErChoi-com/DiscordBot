// Functions that run inside the page (Playwright serializes them), so they
// must not reference anything outside their own bodies.

export interface Field {
  ref: string;
  kind: string;
  label: string;
  required: boolean;
  value: string;
  options?: string[];
  accept?: string;
}

// Every usable form control in one frame, stamped with data-na-ref so later
// calls can address it. Radio and checkbox groups become one entry whose
// options are their members' labels (also stamped, as data-na-opt).
export function collectFields(prefix: string): Field[] {
  const clean = (t: string | null | undefined) => (t ?? "").replace(/\s+/g, " ").trim();
  const shown = (el: Element) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none";
  };
  const ownText = (node: Element) => {
    const copy = node.cloneNode(true) as Element;
    copy.querySelectorAll("input,select,textarea,option,[role=listbox]").forEach((c) => c.remove());
    return clean(copy.textContent);
  };
  let scope: Document | ShadowRoot = document;
  const byIds = (ids: string | null) => clean((ids ?? "").split(/\s+/).map((id) => {
    const n = id ? (scope.getElementById?.(id) ?? document.getElementById(id)) : null;
    return n ? n.textContent : "";
  }).join(" "));
  const labelsOf = (el: Element) => ("labels" in el ? [...((el as HTMLInputElement).labels ?? [])] : []);
  const labelOf = (el: Element) => {
    const own = labelsOf(el);
    if (own.length && ownText(own[0])) return ownText(own[0]);
    if (el.getAttribute("aria-label")) return clean(el.getAttribute("aria-label"));
    const byLabelledBy = byIds(el.getAttribute("aria-labelledby"));
    if (byLabelledBy) return byLabelledBy;
    let node = el.parentElement;
    for (let i = 0; node && i < 4; i++, node = node.parentElement) {
      if (node.querySelectorAll("input,select,textarea").length > 1) break;
      const l = node.querySelector("label,legend,[class*=label],[class*=Label]");
      if (l && !l.contains(el) && ownText(l)) return ownText(l);
    }
    const input = el as HTMLInputElement;
    return clean(input.placeholder || input.name || el.id);
  };
  const questionOf = (members: Element[]) => {
    let node = members[0].parentElement;
    while (node && !members.every((m) => node!.contains(m))) node = node.parentElement;
    for (let i = 0; node && i < 4; i++, node = node.parentElement) {
      const byLabelledBy = byIds(node.getAttribute("aria-labelledby"));
      if (byLabelledBy) return byLabelledBy;
      const legend = node.querySelector("legend");
      if (legend && ownText(legend)) return ownText(legend);
      const prev = node.previousElementSibling;
      if (prev && ownText(prev)) return ownText(prev).slice(0, 300);
      const l = [...node.querySelectorAll("label,[class*=label],[class*=question]")]
        .find((x) => !members.some((m) => x.contains(m) || labelsOf(m).includes(x as HTMLLabelElement)));
      if (l && ownText(l)) return ownText(l).slice(0, 300);
    }
    return (members[0] as HTMLInputElement).name ?? "";
  };

  const out: Field[] = [];
  const groups = new Map<string, { ref: string; members: HTMLInputElement[] }>();
  let n = 0;
  // Open shadow roots too (web-component forms); Playwright's CSS engine
  // pierces them, so the data-na-ref stamps stay addressable.
  const deepAll = (root: Document | ShadowRoot, selector: string): Element[] => {
    const found = [...root.querySelectorAll(selector)];
    for (const host of root.querySelectorAll("*")) if (host.shadowRoot) found.push(...deepAll(host.shadowRoot, selector));
    return found;
  };
  for (const el of deepAll(document, "input,select,textarea,[role=combobox]:not(input)")) {
    const input = el as HTMLInputElement;
    scope = el.getRootNode() as Document | ShadowRoot;
    const type = (el.getAttribute("type") ?? el.tagName).toLowerCase();
    if (["hidden", "submit", "button", "reset", "image"].includes(type)) continue;
    const choice = type === "radio" || type === "checkbox";
    const labelShown = choice && labelsOf(el).some((l) => shown(l));
    if (type !== "file" && !shown(el) && !labelShown) continue;
    if (el.closest("[aria-hidden=true]") || input.disabled) continue;
    if (choice && input.name) {
      const key = `${type}:${input.name}`;
      if (!groups.has(key)) groups.set(key, { ref: prefix + n++, members: [] });
      const g = groups.get(key)!;
      g.members.push(input);
      el.setAttribute("data-na-ref", g.ref);
      continue;
    }
    const ref = prefix + n++;
    el.setAttribute("data-na-ref", ref);
    const isSelect = el.tagName === "SELECT";
    const combo = el.getAttribute("role") === "combobox" || !!el.getAttribute("aria-autocomplete");
    const label = labelOf(el);
    const select = el as HTMLSelectElement;
    const item: Field = {
      ref, kind: isSelect ? "select" : combo ? "combobox" : type, label: label.slice(0, 300),
      required: input.required || el.getAttribute("aria-required") === "true" || /\*\s*$/.test(label),
      value: isSelect ? clean(select.selectedOptions[0]?.textContent) : combo && !("value" in el) ? clean(el.textContent) : input.value ?? "",
    };
    // A combobox shows its choice beside the input (react-select's
    // single-value div), not in it: read the control box minus placeholders.
    if (combo && !item.value) {
      const box = el.closest("[class*=control],[class*=Control]") ?? el.parentElement?.parentElement?.parentElement;
      const shownValue = box ? ownText(box).replace(/^(Select\.*|Choose\.*|Start typing\.*)$/i, "") : "";
      if (shownValue && shownValue !== label) item.value = shownValue;
    }
    if (isSelect) item.options = [...select.options].map((o) => clean(o.textContent)).filter(Boolean).slice(0, 60);
    if (type === "file") item.accept = input.accept ?? "";
    out.push(item);
  }
  for (const [key, g] of groups) {
    const kind = key.split(":")[0];
    const options = g.members.map((m) => {
      const own = labelsOf(m);
      const t = own.length ? ownText(own[0]) : clean(m.value);
      m.setAttribute("data-na-opt", t);
      return t;
    });
    const single = g.members.length === 1;
    const label = single && kind === "checkbox" ? options[0] : questionOf(g.members);
    out.push({
      ref: g.ref, kind: single ? kind : `${kind}_group`, label: label.slice(0, 300), options: options.slice(0, 60),
      required: g.members.some((m) => m.required || m.getAttribute("aria-required") === "true") || /\*\s*$/.test(label),
      value: g.members.filter((m) => m.checked).map((m) => m.getAttribute("data-na-opt") ?? "").join("; "),
    });
  }
  return out;
}

// Index of the one member whose option label matches `wanted` (exact, then
// prefix, then a unique substring), or -1.
export function pickOption(elements: Element[], wanted: string): number {
  const norm = (t: string | null) => (t ?? "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  const w = norm(wanted);
  const texts = elements.map((e) => norm(e.getAttribute("data-na-opt") ?? e.textContent));
  let i = texts.findIndex((t) => t === w);
  if (i < 0) i = texts.findIndex((t) => t.length > 1 && (t.startsWith(w) || w.startsWith(t)));
  if (i < 0) {
    const hits = texts.map((t, k) => [t, k] as const).filter(([t]) => t.includes(w));
    if (hits.length === 1) i = hits[0][1];
  }
  return i;
}
