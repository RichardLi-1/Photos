// The writeup Markdown reader (src/markdown.ts) and the writeups it has to render.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { inline, parse, safeHref } from "../src/markdown.ts";
import { CASE_STUDY, writeup } from "../src/writeups.ts";

const text = (v: string) => ({ t: "text", v });

test("markdown: headings, wrapped paragraphs and lists", () => {
  assert.deepEqual(parse("# Title\n\nOne line\nwraps here.\n\n- a\n- b\n  continued\n\n1. x\n2. y\n"), [
    { t: "h", level: 1, v: [text("Title")] },
    { t: "p", v: [text("One line wraps here.")] },
    { t: "ul", items: [[text("a")], [text("b continued")]] },
    { t: "ol", items: [[text("x")], [text("y")]] },
  ]);
});

test("markdown: a block right after a list or paragraph starts a new block", () => {
  assert.deepEqual(parse("text\n## Next\n- a\n## After").map((b) => b.t), ["p", "h", "ul", "h"]);
});

test("markdown: tables skip the separator row; code fences keep their lines", () => {
  assert.deepEqual(parse("| a | b |\n|---|:-:|\n| 1 | `2` |"), [
    { t: "table", head: [[text("a")], [text("b")]], rows: [[[text("1")], [{ t: "code", v: "2" }]]] },
  ]);
  assert.deepEqual(parse("```\nx = 1\n\ny = 2\n```\nafter"), [{ t: "code", v: "x = 1\n\ny = 2" }, { t: "p", v: [text("after")] }]);
});

test("markdown: inline code, links, bold and italic", () => {
  assert.deepEqual(inline("Use `k`, see [docs](https://x.y) and *this* or **that**."), [
    text("Use "), { t: "code", v: "k" }, text(", see "), { t: "link", v: "docs", href: "https://x.y" },
    text(" and "), { t: "em", v: "this" }, text(" or "), { t: "strong", v: "that" }, text("."),
  ]);
  assert.deepEqual(inline("2 * 3 * 4"), [text("2 * 3 * 4")]);  // spaced asterisks aren't emphasis
});

test("markdown: display math, multi-line or on one line", () => {
  assert.deepEqual(parse("$$\na = b\n+ c\n$$\n\n$$ x^2 $$"), [{ t: "math", v: "a = b\n+ c" }, { t: "math", v: "x^2" }]);
});

test("markdown: inline math follows GitHub's no-space rule; struck text", () => {
  assert.deepEqual(inline("keep $k = 60$ of ~~gristmill~~"), [
    text("keep "), { t: "math", v: "k = 60" }, text(" of "), { t: "del", v: "gristmill" },
  ]);
  assert.deepEqual(inline("costs $5 and $10"), [text("costs $5 and $10")]);
});

test("markdown: an image alone on a line is a figure; the lines under it are its caption", () => {
  assert.deepEqual(parse("![A windmill](images/w.jpg)\nPhoto by [g](https://f.l), CC BY.\n\nNext."), [
    { t: "figure", alt: "A windmill", src: "images/w.jpg",
      caption: [text("Photo by "), { t: "link", v: "g", href: "https://f.l" }, text(", CC BY.")] },
    { t: "p", v: [text("Next.")] },
  ]);
  assert.deepEqual(parse("![x](a.svg)\n| a |\n|---|\n| b |").map((b) => b.t), ["figure", "table"]);
});

test("markdown: only web and relative links survive", () => {
  assert.equal(safeHref("https://example.com"), "https://example.com");
  assert.equal(safeHref("mailto:a@b.c"), "mailto:a@b.c");
  assert.equal(safeHref("?read=x"), "?read=x");
  assert.equal(safeHref("javascript:alert(1)"), undefined);
  assert.equal(safeHref("data:text/html,x"), undefined);
});

test("writeups: unknown and inherited slugs are not writeups", () => {
  assert.ok(writeup(CASE_STUDY));
  assert.equal(writeup("nope"), undefined);
  assert.equal(writeup("constructor"), undefined);
});

test("writeups: the case study parses, and every figure it shows exists", () => {
  const docs = new URL("../../docs/", import.meta.url);
  const blocks = parse(readFileSync(new URL("photos-integration-case-study.md", docs), "utf8"));
  assert.equal(blocks[0].t, "h");
  const h2 = blocks.flatMap((b) => (b.t === "h" && b.level === 2 ? [b.v.map((s) => s.v).join("")] : []));
  assert.ok(h2.includes("Accomplished") && h2.includes("Currently completing"), h2.join(" | "));
  const figures = blocks.flatMap((b) => (b.t === "figure" ? [b] : []));
  assert.ok(figures.length >= 7);
  for (const f of figures) {
    assert.match(f.src, /^images\/case-study\//);  // the only folder Writeup.tsx bundles
    assert.ok(readFileSync(new URL(f.src, docs)).length > 0, f.src);
    assert.ok(f.alt && f.caption.length, `${f.src} needs alt text and a caption`);
  }
  assert.ok(blocks.some((b) => b.t === "math"));
  // bold, italic and struck spans don't nest, so math or code inside them would show up as raw text
  const spans = blocks.flatMap((b) => ("v" in b && Array.isArray(b.v) ? b.v : b.t === "figure" ? b.caption : []));
  for (const s of spans) if (s.t === "strong" || s.t === "em" || s.t === "del") assert.doesNotMatch(s.v, /[$`]/, s.v);
});

// The shorter versions of the case study (glance, short, medium) follow the same rules as the full one.
for (const size of ["glance", "short", "medium"]) {
  test(`writeups: the ${size} case study parses, ends the same way, and every figure it shows exists`, () => {
    const docs = new URL("../../docs/", import.meta.url);
    const blocks = parse(readFileSync(new URL(`photos-integration-case-study-${size}.md`, docs), "utf8"));
    const plain = (v: { v: string }[]) => v.map((s) => s.v).join("");
    const first = blocks[0];
    assert.ok(first.t === "h" && first.level === 1, "starts with an H1");
    assert.equal(plain(first.v), "Every photo, one sentence away");
    const h2 = blocks.flatMap((b) => (b.t === "h" && b.level === 2 ? [plain(b.v)] : []));
    assert.deepEqual(h2.slice(-2), ["Accomplished", "Currently completing"], h2.join(" | "));
    for (const b of blocks) {
      if (b.t !== "figure") continue;
      assert.match(b.src, /^images\/case-study\//);
      assert.ok(readFileSync(new URL(b.src, docs)).length > 0, b.src);
      assert.ok(b.alt && b.caption.length, `${b.src} needs alt text and a caption`);
    }
    // no bold, italic or struck span may wrap math or code, in text, captions, lists or table cells
    const spans = blocks.flatMap((b) =>
      b.t === "figure" ? b.caption
      : b.t === "table" ? [...b.head, ...b.rows.flat()].flat()
      : b.t === "ul" || b.t === "ol" ? b.items.flat()
      : b.t === "h" || b.t === "p" ? b.v
      : []);
    for (const s of spans) if (s.t === "strong" || s.t === "em" || s.t === "del") assert.doesNotMatch(s.v, /[$`]/, s.v);
  });
}

test("writeups: ?len picks a version; unknown or missing falls back to the initial one", async () => {
  const { versionIndex, writeup, CASE_STUDY } = await import("../src/writeups.ts");
  const w = writeup(CASE_STUDY)!;
  assert.deepEqual(w.versions.map((v) => v.key), ["glance", "short", "medium", "full"]);
  assert.equal(versionIndex(w, "short"), 1);
  assert.equal(versionIndex(w, null), w.versions.findIndex((v) => v.key === w.initial));
  assert.equal(versionIndex(w, "constructor"), versionIndex(w, null));
});

test("writeups: reading time counts prose words only, at least a minute", async () => {
  const { readingMinutes } = await import("../src/writeups.ts");
  const prose = Array(460).fill("word").join(" ");
  assert.equal(readingMinutes(prose), 2);
  assert.equal(readingMinutes(`${prose}\n\n$$\n${Array(900).fill("x").join(" ")}\n$$\n| ${Array(900).fill("y").join(" ")} |\n![a](b.svg)`), 2);
  assert.equal(readingMinutes("just a few words"), 1);
});

test("writeups: the shorter versions really are shorter, in order", async () => {
  const { readingMinutes } = await import("../src/writeups.ts");
  const docs = new URL("../../docs/", import.meta.url);
  const mins = ["-glance", "-short", "-medium", ""].map((s) => readingMinutes(readFileSync(new URL(`photos-integration-case-study${s}.md`, docs), "utf8")));
  for (let i = 1; i < mins.length; i++) assert.ok(mins[i] > mins[i - 1], mins.join(" < "));
});
