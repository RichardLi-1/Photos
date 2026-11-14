// Long-form writeups, opened with `?read=<slug>` (main.tsx). Each is a Markdown file in docs/, so the repo and the
// site show the same text. A writeup is bundled at build time as its own chunks and only fetched when opened.
// Only the files listed here ship with the site; the rest of docs/ stays out of the bundle.
// A writeup can come in several lengths (`?read=<slug>&len=<key>`), shortest first; the page has a slider for them.

export type Version = { key: string; label: string; load: () => Promise<{ default: string }> };
export type Writeup = { title: string; versions: Version[]; initial: string };

export const CASE_STUDY = "photos-case-study";

export const WRITEUPS: Record<string, Writeup> = {
  [CASE_STUDY]: {
    title: "Every photo, one sentence away",
    versions: [
      { key: "glance", label: "Glance", load: () => import("../../docs/photos-integration-case-study-glance.md?raw") },
      { key: "short", label: "Short", load: () => import("../../docs/photos-integration-case-study-short.md?raw") },
      { key: "medium", label: "Medium", load: () => import("../../docs/photos-integration-case-study-medium.md?raw") },
      { key: "full", label: "Full", load: () => import("../../docs/photos-integration-case-study.md?raw") },
    ],
    initial: "full",
  },
};

export function writeup(slug: string): Writeup | undefined {
  return Object.hasOwn(WRITEUPS, slug) ? WRITEUPS[slug] : undefined;  // not "constructor" and friends
}

/** The version a `len` value asks for, else the writeup's initial one. */
export function versionIndex(w: Writeup, len: string | null): number {
  const i = w.versions.findIndex((v) => v.key === len);
  return i >= 0 ? i : Math.max(0, w.versions.findIndex((v) => v.key === w.initial));
}

/** Reading time in whole minutes (at least 1): prose words at ~230 a minute; math, tables and figure lines skipped. */
export function readingMinutes(md: string): number {
  const prose = md
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .split("\n")
    .filter((l) => !/^\s*(\||!\[)/.test(l))
    .join(" ")
    .replace(/\$[^$]*\$/g, " ");
  const words = prose.split(/\s+/).filter((w) => /[A-Za-z0-9]/.test(w)).length;
  return Math.max(1, Math.round(words / 230));
}
