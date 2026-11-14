#!/usr/bin/env python3
"""Charts for docs/photos-integration-case-study.md -> docs/images/case-study/*.svg. Stdlib only, no model.

The numbers are copied from the eval_tags.py runs made while tuning the tagger (logged in that session); re-running
eval_tags.py today gives the final row only, because the earlier vocabularies and settings no longer exist.
Each SVG carries its own light and dark colors (prefers-color-scheme), so it reads on GitHub and in the web app.

  python3 search/experiments/case_study_charts.py
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "docs", "images", "case-study")
FONT = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Helvetica, Arial, sans-serif"

# Validated pair (dataviz validator, both modes): series 1 blue, series 2 orange. Text never wears series colors.
STYLE = f"""<style>
  text {{ font-family: {FONT}; }}
  .bg {{ fill: #fcfcfb; }}
  .grid {{ stroke: #e6e5e1; stroke-width: 1; }}
  .ref {{ stroke: #8a8984; stroke-width: 1; }}
  .tick {{ fill: #6b6a66; font-size: 13px; }}
  .axis {{ fill: #52514e; font-size: 14px; }}
  .label {{ fill: #0b0b0b; font-size: 15px; font-weight: 600; }}
  .note {{ fill: #52514e; font-size: 13px; }}
  .s1 {{ stroke: #2a78d6; fill: #2a78d6; }}
  .s2 {{ stroke: #eb6834; fill: #eb6834; }}
  .s0 {{ stroke: #a3a29d; fill: #a3a29d; }}
  .line {{ fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
  .ring {{ stroke: #fcfcfb; stroke-width: 2; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #1a1a19; }}
    .grid {{ stroke: #31312f; }}
    .ref {{ stroke: #8f8e88; }}
    .tick {{ fill: #a8a79f; }}
    .axis, .note {{ fill: #c3c2b7; }}
    .label {{ fill: #f0efec; }}
    .s1 {{ stroke: #3987e5; fill: #3987e5; }}
    .s2 {{ stroke: #d95926; fill: #d95926; }}
    .s0 {{ stroke: #6f6e69; fill: #6f6e69; }}
    .ring {{ stroke: #1a1a19; }}
    .line {{ fill: none; }}
  }}
</style>"""


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-labelledby="t d">\n<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n{STYLE}\n'
            f'<rect class="bg" width="{w}" height="{h}" rx="14"/>\n{body}\n</svg>\n')


def text(x, y, s, cls, anchor="start"):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{s}</text>'


def dot(x, y, cls):
    return f'<circle class="{cls} ring" cx="{x:.1f}" cy="{y:.1f}" r="5" style="paint-order: stroke"/>' \
           f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="4" style="stroke: none"/>'


def legend(x, y, items):
    out, cx = [], x
    for cls, name in items:
        out.append(f'<rect class="{cls}" x="{cx}" y="{y - 9}" width="12" height="12" rx="3" style="stroke: none"/>')
        out.append(text(cx + 18, y + 1, name, "axis"))
        cx += 18 + len(name) * 7.2 + 22
    return "\n".join(out)


def findability():
    """Findable photos vs keywords per photo: more concepts flattens out; the two fixes jump above the curve."""
    W, H, L, R, T, B = 560, 360, 56, 24, 64, 58
    x0, x1, y0, y1 = 0, 90, 80, 100
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    Y = lambda v: H - B - (v - y0) / (y1 - y0) * (H - T - B)
    sweep = [(13.7, 83.0, "k=10"), (30.5, 90.9, "k=25"), (47.5, 93.5, "k=40"), (64.0, 95.0, "k=60"), (75.4, 95.8, "k=80")]
    fixes = [(64.0, 95.0), (70.6, 97.9), (66.5, 98.3)]
    b = [legend(L, 30, [("s1", "Keeping more concepts per photo"), ("s2", "The two fixes")])]
    for v in range(80, 101, 5):
        b.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        b.append(text(L - 8, Y(v) + 4, f"{v}%", "tick", "end"))
    for v in range(0, 91, 20):
        b.append(text(X(v), H - B + 18, str(v), "tick", "middle"))
    b.append(text((L + W - R) / 2, H - 14, "Keywords per photo", "axis", "middle"))
    b.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{Y(95):.1f}" y2="{Y(95):.1f}"/>')
    b.append(text(L + 6, Y(95) - 6, "95% target", "note"))
    b.append(f'<polyline class="s1 line" points="{" ".join(f"{X(a):.1f},{Y(c):.1f}" for a, c, _ in sweep)}"/>')
    b.append(f'<polyline class="s2 line" points="{" ".join(f"{X(a):.1f},{Y(c):.1f}" for a, c in fixes)}"/>')
    for a, c, k in sweep:
        b.append(dot(X(a), Y(c), "s1"))
        if k == "k=25":
            b.append(text(X(a) - 10, Y(c) - 9, k, "note", "end"))
        else:
            b.append(text(X(a), Y(c) + 21, k, "note", "middle"))
    b.append(dot(X(70.6), Y(97.9), "s2"))
    b.append(dot(X(66.5), Y(98.3), "s2"))
    b.append(text(X(70.6) + 12, Y(97.9) + 2, "97.9%", "label"))
    b.append(text(X(70.6) + 12, Y(97.9) + 18, "people words", "note"))
    b.append(text(X(66.5) - 12, Y(98.3) - 8, "98.3%", "label", "end"))
    b.append(text(X(66.5) - 12, Y(98.3) + 8, "rare words dropped", "note", "end"))
    return svg(W, H, "Findable photos against keywords per photo",
               "Keeping more concepts per photo raised findability from 83.0% (k=10) to 95.8% (k=80) and flattened out. "
               "Keeping people words reached 97.9% at about 71 keywords; dropping rare words reached 98.3% at 66.",
               "\n".join(b))


def man():
    """Recall and precision of the tag "man" at different z-score bars (Flickr1k captions as truth)."""
    W, H, L, R, T, B = 560, 340, 56, 120, 64, 58
    zs = [0.5, 1.0, 1.5, 2.0]
    rec = [87, 72, 45, 22]
    prec = [55, 71, 84, 91]
    X = lambda v: L + (v - 0.25) / 2.0 * (W - L - R)
    Y = lambda v: H - B - v / 100 * (H - T - B)
    b = [legend(L, 30, [("s1", "Recall: photos of men it caught"), ("s2", "Precision: right when used")])]
    for v in range(0, 101, 25):
        b.append(f'<line class="grid" x1="{L}" x2="{W - R + 10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        b.append(text(L - 8, Y(v) + 4, f"{v}%", "tick", "end"))
    for z in zs:
        b.append(text(X(z), H - B + 18, f"{z:.1f}", "tick", "middle"))
    b.append(text((L + W - R) / 2, H - 14, "z-score bar for keeping “man”", "axis", "middle"))
    for z, name in ((1.0, "people-word bar: 72% / 71%"), (2.0, "normal bar")):
        b.append(f'<line class="ref" x1="{X(z):.1f}" x2="{X(z):.1f}" y1="{T - 6}" y2="{H - B}"/>')
        b.append(text(X(z), T - 12, name, "note", "middle"))
    for cls, ys in (("s1", rec), ("s2", prec)):
        b.append(f'<polyline class="{cls} line" points="{" ".join(f"{X(z):.1f},{Y(v):.1f}" for z, v in zip(zs, ys))}"/>')
        for z, v in zip(zs, ys):
            b.append(dot(X(z), Y(v), cls))
    b.append(text(X(2.0) + 12, Y(91) + 4, "91% right", "label"))
    b.append(text(X(2.0) + 12, Y(22) + 4, "22% caught", "label"))
    return svg(W, H, "How the bar for “man” trades recall for precision",
               "At z 0.5, 1.0, 1.5 and 2.0, recall was 87, 72, 45 and 22 percent and precision 55, 71, 84 and 91 percent. "
               "The normal bar (z 2) caught only 22% of photos of men; the people-word bar (z 1) caught 72% at 71% precision.",
               "\n".join(b))


def misses():
    """Caption words behind the photos still missed at k=60, before the people-word fix."""
    words = [("man", 21, 1), ("men", 18, 1), ("woman", 10, 1), ("shirt", 8, 0), ("standing", 8, 0), ("people", 7, 1),
             ("boy", 4, 1), ("young", 4, 0)]
    W, row, L, T = 560, 30, 92, 60
    H = T + row * len(words) + 30
    X = lambda v: L + v / 24 * (W - L - 56)
    b = [legend(L, 30, [("s1", "People words"), ("s0", "Other words")])]
    for i, (w, n, people) in enumerate(words):
        y = T + i * row
        x1 = X(n)
        b.append(text(L - 10, y + 15, w, "axis", "end"))
        # 4px rounded data end, square at the baseline
        b.append(f'<path class="{"s1" if people else "s0"}" style="stroke: none" d="M{L},{y + 3} H{x1 - 4:.1f} '
                 f'Q{x1:.1f},{y + 3} {x1:.1f},{y + 7} V{y + 17} Q{x1:.1f},{y + 21} {x1 - 4:.1f},{y + 21} H{L} Z"/>')
        b.append(text(x1 + 8, y + 16, str(n), "label"))
    b.append(f'<line class="ref" x1="{L}" x2="{L}" y1="{T - 4}" y2="{T + row * len(words) - 4}"/>')
    b.append(text(L, H - 10, "Missed photos with the word in at least two of their five captions", "note"))
    return svg(W, H, "The words behind the misses",
               "Of the 50 photos still missed at k=60: man 21, men 18, woman 10, shirt 8, standing 8, people 7, boy 4, young 4.",
               "\n".join(b))


def bar(x0, x1, y, h, cls):
    """A horizontal bar from x0 to x1: square at the baseline, 4px rounded data end."""
    if x1 - x0 < 1:
        return f'<rect class="{cls}" style="stroke: none" x="{x0}" y="{y}" width="1.5" height="{h}"/>'
    r = min(4, (x1 - x0) / 2, h / 2)
    return (f'<path class="{cls}" style="stroke: none" d="M{x0},{y} H{x1 - r:.1f} Q{x1:.1f},{y} {x1:.1f},{y + r} '
            f'V{y + h - r} Q{x1:.1f},{y + h} {x1 - r:.1f},{y + h} H{x0} Z"/>')


def query_types():
    """hit@1 on the 91-query eval by query type, plain SigLIP2 vs with the query parser (hard date/place filters, OCR).
    Sources: search/experiments/results/eval_plain_20261015-023857.json and eval_parse_20261015-042543.json."""
    rows = [("time", 0.0, 1.0), ("caption", 0.5, 0.667), ("text in photo", 0.933, 1.0), ("object / scene", 0.733, 0.733),
            ("place", 1.0, 1.0), ("place + object", 0.833, 0.667), ("same room", 0.0, 0.0), ("all 91 queries", 0.593, 0.736)]
    W, L, T, row = 560, 124, 58, 38
    H = T + row * len(rows) + 34
    X = lambda v: L + v * (W - L - 64)
    b = [legend(L, 30, [("s0", "Plain search"), ("s1", "With the query parser")])]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T - 6}" y2="{T + row * len(rows) - 6}"/>')
        b.append(text(X(v), T + row * len(rows) + 12, f"{v:.0%}", "tick", "middle"))
    for i, (name, before, after) in enumerate(rows):
        y = T + i * row
        if name.startswith("all"):
            b.append(f'<line class="ref" x1="{L - 110}" x2="{W - 16}" y1="{y - 7}" y2="{y - 7}"/>')
        b.append(text(L - 10, y + 17, name, "axis", "end"))
        b.append(bar(L, X(before), y, 11, "s0"))
        b.append(bar(L, X(after), y + 13, 11, "s1"))
        b.append(text(max(X(before), L + 2) + 6, y + 10, f"{before:.0%}", "note"))
        b.append(text(max(X(after), L + 2) + 6, y + 23, f"{after:.0%}", "label"))
    b.append(text(L, H - 6, "Share of queries with the right photo first (hit@1)", "note"))
    return svg(W, H, "Search accuracy by query type, before and after the query parser",
               "hit@1 before → after: time 0% → 100%, caption 50% → 67%, text in photo 93% → 100%, object/scene 73% → 73%, "
               "place 100% → 100%, place + object 83% → 67%, same room 0% → 0%, all 91 queries 59% → 74%.",
               "\n".join(b))


def same_place():
    """Raw SigLIP2 vs the same-place head. Sources: docs/same-place-head.md (results table and product check)."""
    rows = [("Same hotel ranked first", "2,400 hotel photos", 0.196, 0.359),
            ("Same hotel ranked first", "whole 21k library", 0.162, 0.306),
            ("Right room in the top 10", "app search, 12 queries", 0.25, 0.417),
            ("Generic scene search (mAP)", "Places365 check", 0.198, 0.198)]
    W, L, T, row = 560, 196, 62, 54
    H = T + row * len(rows) + 30
    X = lambda v: L + v / 0.5 * (W - L - 40)
    b = [legend(24, 30, [("s0", "SigLIP2 alone"), ("s1", "With the same-place head")])]
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        b.append(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T - 8}" y2="{T + row * len(rows) - 14}"/>')
        b.append(text(X(v), T + row * len(rows) + 4, f"{v:.1f}", "tick", "middle"))
    for i, (name, sub, raw, head) in enumerate(rows):
        y = T + i * row + 12
        b.append(text(24, y - 2, name, "axis"))
        b.append(text(24, y + 15, sub, "note"))
        b.append(f'<line class="s1" style="stroke-width: 2" x1="{X(raw):.1f}" x2="{X(head):.1f}" y1="{y + 4}" y2="{y + 4}"/>')
        b.append(dot(X(raw), y + 4, "s0"))
        b.append(dot(X(head), y + 4, "s1"))
        if head > raw:
            b.append(text(X(raw) - 10, y + 9, f"{raw:.3f}".lstrip("0"), "note", "end"))
            b.append(text(X(head) + 10, y + 9, f"{head:.3f}".lstrip("0"), "label"))
        else:
            b.append(text(X(head) + 10, y + 9, f"{head:.3f}".lstrip("0") + " both", "label"))
    return svg(W, H, "The same-place head against SigLIP2 alone",
               "Same hotel ranked first: .196 → .359 on 2,400 hotel photos and .162 → .306 across the 21k library. "
               "Right room in the top 10 in the app's search: .25 → .417. Generic scene search mAP unchanged at .198.",
               "\n".join(b))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, make in (("findability.svg", findability), ("people-words.svg", man), ("misses.svg", misses),
                       ("query-types.svg", query_types), ("same-place.svg", same_place)):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(make())
        print("wrote", os.path.relpath(os.path.join(OUT, name), ROOT))
