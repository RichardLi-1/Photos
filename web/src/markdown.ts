// A small Markdown reader for the writeups bundled into the app (src/writeups.ts). It covers what docs/*.md use:
// #–### headings, paragraphs, - and 1. lists (flattened), pipe tables, ``` code blocks, $$ display math $$, figures
// (an image alone on its line, with the lines right under it as the caption), and inline `code`, $math$,
// [links](url), **bold**, *italic* and ~~struck~~ text. GitHub renders the same files the same way.
// It returns plain data; Writeup.tsx turns it into elements (no raw HTML from the file).

export type Inline =
  | { t: "text" | "code" | "strong" | "em" | "del" | "math"; v: string }
  | { t: "link"; v: string; href: string };
export type Block =
  | { t: "h"; level: 1 | 2 | 3; v: Inline[] }
  | { t: "p"; v: Inline[] }
  | { t: "ul" | "ol"; items: Inline[][] }
  | { t: "table"; head: Inline[][]; rows: Inline[][][] }
  | { t: "code"; v: string }
  | { t: "math"; v: string }
  | { t: "figure"; src: string; alt: string; caption: Inline[] };

const HEADING = /^(#{1,3})\s+(.*)$/;
const ITEM = /^\s*([-*]|\d+\.)\s+(.*)$/;
const IMAGE = /^!\[([^\]]*)\]\(([^)\s]+)\)\s*$/;
const STARTS_BLOCK = /^(#{1,3}\s|```|\$\$|!\[|\||\s*([-*]|\d+\.)\s)/;

export function parse(md: string): Block[] {
  const lines = md.replace(/\r\n?/g, "\n").split("\n");
  const out: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    if (line.startsWith("```")) {
      const body: string[] = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) body.push(lines[i]);
      i++;  // the closing fence
      out.push({ t: "code", v: body.join("\n") });
      continue;
    }

    if (line.trim().startsWith("$$")) {  // $$ on its own line … $$, or $$ … $$ on one line
      const one = /^\s*\$\$(.+)\$\$\s*$/.exec(line);
      if (one) { out.push({ t: "math", v: one[1].trim() }); i++; continue; }
      const body: string[] = [line.trim().slice(2)];
      for (i++; i < lines.length && !lines[i].trim().endsWith("$$"); i++) body.push(lines[i]);
      if (i < lines.length) body.push(lines[i].trim().slice(0, -2));
      i++;
      out.push({ t: "math", v: body.join("\n").trim() });
      continue;
    }

    const img = IMAGE.exec(line);
    if (img) {
      const cap: string[] = [];
      for (i++; i < lines.length && lines[i].trim() && !STARTS_BLOCK.test(lines[i]); i++) cap.push(lines[i].trim());
      out.push({ t: "figure", alt: img[1], src: img[2], caption: inline(cap.join(" ")) });
      continue;
    }

    const h = HEADING.exec(line);
    if (h) {
      out.push({ t: "h", level: h[1].length as 1 | 2 | 3, v: inline(h[2].trim()) });
      i++;
      continue;
    }

    if (line.startsWith("|")) {
      const rows: string[][] = [];
      for (; i < lines.length && lines[i].startsWith("|"); i++) rows.push(cells(lines[i]));
      const sep = rows.length > 1 && rows[1].every((c) => /^:?-+:?$/.test(c));
      out.push({ t: "table", head: rows[0].map(inline), rows: rows.slice(sep ? 2 : 1).map((r) => r.map(inline)) });
      continue;
    }

    const first = ITEM.exec(line);
    if (first) {
      const items: string[] = [];
      for (; i < lines.length && lines[i].trim(); i++) {
        const m = ITEM.exec(lines[i]);
        if (m) items.push(m[2].trim());
        else if (STARTS_BLOCK.test(lines[i])) break;
        else items[items.length - 1] += " " + lines[i].trim();  // a wrapped item
      }
      out.push({ t: /\d/.test(first[1]) ? "ol" : "ul", items: items.map(inline) });
      continue;
    }

    const para = [line.trim()];
    for (i++; i < lines.length && lines[i].trim() && !STARTS_BLOCK.test(lines[i]); i++) para.push(lines[i].trim());
    out.push({ t: "p", v: inline(para.join(" ")) });
  }
  return out;
}

function cells(row: string): string[] {
  return row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

// Inline math follows GitHub's rule: no space just inside the dollars, so "$5 and $10" stays text.
const SPAN = /`([^`]+)`|\$([^$\s](?:[^$]*[^$\s])?)\$|\[([^\]]+)\]\(([^)\s]+)\)|\*\*([^*]+)\*\*|~~([^~]+)~~|\*([^*\s][^*]*)\*/g;

export function inline(s: string): Inline[] {
  const out: Inline[] = [];
  let last = 0;
  for (const m of s.matchAll(SPAN)) {
    if (m.index > last) out.push({ t: "text", v: s.slice(last, m.index) });
    if (m[1] !== undefined) out.push({ t: "code", v: m[1] });
    else if (m[2] !== undefined) out.push({ t: "math", v: m[2] });
    else if (m[3] !== undefined) out.push({ t: "link", v: m[3], href: m[4] });
    else if (m[5] !== undefined) out.push({ t: "strong", v: m[5] });
    else if (m[6] !== undefined) out.push({ t: "del", v: m[6] });
    else out.push({ t: "em", v: m[7] });
    last = m.index + m[0].length;
  }
  if (last < s.length) out.push({ t: "text", v: s.slice(last) });
  return out;
}

/** Links may point to the web (http, https, mailto) or stay relative; any other scheme (javascript:, data:) is dropped. */
export function safeHref(href: string): string | undefined {
  return /^[a-z][a-z0-9+.-]*:/i.test(href) && !/^(https?|mailto):/i.test(href) ? undefined : href;
}
