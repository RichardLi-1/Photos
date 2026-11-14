import katex from "katex";
import "katex/dist/katex.min.css";
import { Fragment, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { Edges } from "./components/Edges";
import { TestBadge } from "./components/TestBadge";
import { parse, safeHref, type Block, type Inline } from "./markdown";
import { startVisits } from "./visits";
import { readingMinutes, versionIndex, writeup, type Writeup as WriteupT } from "./writeups";

const REDUCED = typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;
const STAGGER_MS = 26, STAGGER_CAP_MS = 900, ANIMATED_BLOCKS = 48;  // the "writing" pass lasts about a second

// Figures the writeups reference, by their path under docs/ ("images/case-study/x.jpg"). Only this folder ships.
const IMAGES = import.meta.glob<string>("../../docs/images/case-study/*.{jpg,png,svg}", {
  eager: true,
  query: "?url",
  import: "default",
});
const imageUrl = (src: string): string | undefined => IMAGES[`../../docs/${src.replace(/^\.\//, "")}`];

/** A writeup page (`?read=<slug>[&len=<key>]`): Markdown from docs/, set for reading, with a length slider. */
export default function Writeup({ slug }: { slug: string }) {
  const w = writeup(slug);
  const [texts, setTexts] = useState<(string | null)[]>(() => w?.versions.map(() => null) ?? []);
  const [failed, setFailed] = useState(false);
  const [at, setAt] = useState(() => (w ? versionIndex(w, new URLSearchParams(location.search).get("len")) : 0));
  const [gen, setGen] = useState(0);  // bumps on every change of length: replays the "writing" animation

  // Every length loads up front (a few small text chunks), so moving the slider is instant and shows reading times.
  useEffect(() => {
    if (!w) return;
    document.title = `${w.title} · Photos`;
    let live = true;
    w.versions.forEach((v, i) => v.load().then(
      (m) => { if (live) setTexts((t) => t.map((x, j) => (j === i ? m.default : x))); },
      () => { if (live && i === at) setFailed(true); },
    ));
    return () => { live = false; };
  }, [w]);  // eslint-disable-line react-hooks/exhaustive-deps -- load once per writeup

  // Visit cards for the hosted demo only (its /api/stats has `demo`); locally nothing is ever sent.
  useEffect(() => {
    fetch("/api/stats").then((r) => (r.ok ? r.json() : null)).then((s) => { if (s?.demo) startVisits(); }).catch(() => {});
  }, []);

  const choose = (i: number) => {
    if (!w || i === at) return;
    setAt(i);
    setGen((g) => g + 1);
    const p = new URLSearchParams(location.search);
    p.set("len", w.versions[i].key);
    history.replaceState(history.state, "", `${location.pathname}?${p}${location.hash}`);
  };

  const md = texts[at] ?? null;
  const blocks = useMemo(() => (md === null ? [] : parse(md)), [md]);
  const minutes = useMemo(() => texts.map((t) => (t === null ? null : readingMinutes(t))), [texts]);

  return (
    <main className="min-h-dvh px-6 pt-20 pb-24">
      <Edges bottom soft />{/* soft edges for text, bottom included (no search pill here); 24px gutters keep text clear */}
      <TestBadge />
      <article className="writeup mx-auto max-w-170">
        <a href={location.pathname} className="back">← Back to search</a>
        {w && w.versions.length > 1 && <LengthSlider w={w} at={at} minutes={minutes} onChange={choose} />}
        {!w ? <p>There’s no writeup called “{slug}”.</p>
          : failed ? <p>This writeup didn’t load. Check your connection and reload the page.</p>
          : (
            <div key={gen} className={gen > 0 && !REDUCED ? "gen" : undefined}>
              {blocks.map((b, i) => {
                const node = block(b, i);
                if (gen === 0 || REDUCED || i >= ANIMATED_BLOCKS) return node;
                return <div key={i} className="gen-block" style={{ "--d": `${Math.min(i * STAGGER_MS, STAGGER_CAP_MS)}ms` } as CSSProperties}>{node}</div>;
              })}
            </div>
          )}
      </article>
    </main>
  );
}

/** The length control: an iOS-style slider with a detent per version, labelled with reading time. */
function LengthSlider({ w, at, minutes, onChange }: {
  w: WriteupT; at: number; minutes: (number | null)[]; onChange: (i: number) => void;
}) {
  const n = w.versions.length;
  const label = (i: number) => `${w.versions[i].label}${minutes[i] ? ` · ${minutes[i]} min read` : ""}`;
  // The knob moves continuously (pos is fractional) and glides to the nearest stop on release, like an iOS slider
  // with detents; the text only changes once it settles. Keyboard and clicks on the track glide the same way.
  const [pos, setPos] = useState(at);
  const [dragging, setDragging] = useState(false);
  const posRef = useRef(at), anim = useRef(0);
  const show = (p: number) => { posRef.current = p; setPos(p); };
  const glide = (to: number) => {
    cancelAnimationFrame(anim.current);
    const from = posRef.current, t0 = performance.now(), ms = REDUCED ? 0 : 220;
    const step = (now: number) => {
      const k = ms ? Math.min(1, (now - t0) / ms) : 1;
      show(from + (to - from) * (1 - (1 - k) ** 3));  // ease-out cubic
      if (k < 1) anim.current = requestAnimationFrame(step);
    };
    anim.current = requestAnimationFrame(step);
  };
  const settle = (p: number) => {
    const i = Math.max(0, Math.min(n - 1, Math.round(p)));
    glide(i);
    if (i !== at) onChange(i);
  };
  useEffect(() => { if (!dragging) glide(at); }, [at]);  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => cancelAnimationFrame(anim.current), []);
  const near = Math.max(0, Math.min(n - 1, Math.round(pos)));
  return (
    <div className="length">
      <div className="length-head">
        <span className="length-value" aria-live="polite">{label(dragging ? near : at)}</span>
      </div>
      <div className="length-row">
        <span className="length-end">Shorter</span>
        <div className={dragging ? "length-track dragging" : "length-track"} style={{ "--f": pos / (n - 1) } as CSSProperties}>
          <input type="range" min={0} max={n - 1} step="any" value={pos} aria-label="Length of the case study"
            aria-valuetext={label(near)}
            onPointerDown={() => { cancelAnimationFrame(anim.current); setDragging(true); }}
            onChange={(e) => show(Number(e.target.value))}
            onPointerUp={() => { setDragging(false); settle(posRef.current); }}
            onPointerCancel={() => { setDragging(false); settle(posRef.current); }}
            onKeyDown={(e) => {
              const to = e.key === "ArrowLeft" || e.key === "ArrowDown" ? at - 1 : e.key === "ArrowRight" || e.key === "ArrowUp" ? at + 1
                : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : null;
              if (to === null) return;
              e.preventDefault();
              settle(to);
            }} />
          <div className="length-ticks" aria-hidden>
            {w.versions.map((v, i) => <i key={v.key} className={i <= pos + 0.001 ? "on" : undefined} />)}
          </div>
        </div>
        <span className="length-end">Longer</span>
      </div>
    </div>
  );
}

function block(b: Block, i: number): ReactNode {
  switch (b.t) {
    case "h": {
      const H = `h${b.level}` as const;
      return <H key={i}>{spans(b.v)}</H>;
    }
    case "p":
      return <p key={i}>{spans(b.v)}</p>;
    case "ul":
      return <ul key={i}>{b.items.map((it, j) => <li key={j}>{spans(it)}</li>)}</ul>;
    case "ol":
      return <ol key={i}>{b.items.map((it, j) => <li key={j}>{spans(it)}</li>)}</ol>;
    case "table":
      return (
        <div key={i} className="table-scroll">
          <table>
            <thead><tr>{b.head.map((c, j) => <th key={j}>{spans(c)}</th>)}</tr></thead>
            <tbody>{b.rows.map((r, j) => <tr key={j}>{r.map((c, k) => <td key={k}>{spans(c)}</td>)}</tr>)}</tbody>
          </table>
        </div>
      );
    case "code":
      return <pre key={i}><code>{b.v}</code></pre>;
    case "math":
      return <div key={i} className="math" dangerouslySetInnerHTML={{ __html: tex(b.v, true) }} />;
    case "figure": {
      const url = imageUrl(b.src);
      return (
        <figure key={i}>
          {url ? <img src={url} alt={b.alt} loading="lazy" decoding="async" /> : <div className="missing">{b.alt}</div>}
          {b.caption.length > 0 && <figcaption>{spans(b.caption)}</figcaption>}
        </figure>
      );
    }
  }
}

function spans(xs: Inline[]): ReactNode {
  return xs.map((x, i) => {
    switch (x.t) {
      case "code": return <code key={i}>{x.v}</code>;
      case "strong": return <strong key={i}>{x.v}</strong>;
      case "em": return <em key={i}>{x.v}</em>;
      case "del": return <del key={i}>{x.v}</del>;
      case "math": return <span key={i} dangerouslySetInnerHTML={{ __html: tex(x.v, false) }} />;
      case "link": {
        const href = safeHref(x.href);
        return href ? <a key={i} href={href} rel="noreferrer">{x.v}</a> : <Fragment key={i}>{x.v}</Fragment>;
      }
      default: return <Fragment key={i}>{x.v}</Fragment>;
    }
  });
}

/** KaTeX's own HTML for one formula. `trust` stays off, so \href, \url and raw HTML commands are refused. */
function tex(v: string, display: boolean): string {
  return katex.renderToString(v, { displayMode: display, throwOnError: false, output: "htmlAndMathml" });
}
