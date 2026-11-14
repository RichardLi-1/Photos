import { useEffect, useLayoutEffect, useRef } from "react";
import { api } from "../api";
import { CASE_STUDY } from "../writeups";
import { Glass } from "./Glass";
import { GAP, Tile, type Pick } from "./Tile";

type Props = { ids: number[]; cols: number; tile: number; width: number; height: number; photos?: number; heroId?: number; onPick: Pick };

const REDUCED = typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;

const LOCK_SPEED = 2.2;    // px/ms over SPEED_WINDOW: a real fling; reading is well under 1, a brisk scroll about 2
const SPEED_WINDOW = 120;  // ms
const INPUT_MS = 1200;     // only a scroll this soon after a wheel or touch event is a swipe (touch momentum outlasts the finger)
const JUMP = 1200;         // px in one frame with no wheel or touch event since the last: a scrollTo, not a swipe
const HOLD_MS = 300;       // the page stays frozen at least this long after catching (touch momentum sends no events)
const MAX_HOLD_MS = 1200;  // and at most this long, even if trackpad momentum keeps coming
const INPUTS = ["wheel", "touchstart", "touchmove", "touchend"] as const;
const clamp = (x: number) => Math.min(1, Math.max(0, x));
const ease = (x: number) => x * x * (3 - 2 * x);  // smoothstep
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/**
 * One full-row item of the wall: a screenful of ordinary-looking tiles. As it scrolls into view the middle tile opens
 * (scroll-linked) into a full-bleed photo under a glass panel with the product story, holds while the stage is pinned,
 * then folds back into a tile before the wall carries on. Transforms + opacity only, written straight to the DOM in rAF.
 */
export function Story({ ids: wallIds, cols, tile, width: W, height: H, photos, heroId, onPick }: Props) {
  const rows = Math.ceil(wallIds.length / cols);
  const step = tile + GAP;
  const stageH = rows * step;
  const D = 1.5 * H;  // scroll distance the stage stays pinned for
  const hr = Math.min(rows - 1, Math.floor(H / 2 / step)), hc = Math.floor((cols - 1) / 2);
  const hero = Math.min(wallIds.length - 1, hr * cols + hc);
  // The demo names a photo with a sharp full-screen version (heroId): the middle tile becomes that photo, so the panel
  // opens into it instead of a small thumbnail stretched across the screen.
  const ids = heroId == null || wallIds.includes(heroId) ? wallIds : wallIds.map((id, i) => (i === hero ? heroId : id));
  const hx = hc * step, hy = hr * step;

  const outer = useRef<HTMLDivElement>(null);
  const grid = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const img = useRef<HTMLImageElement>(null);
  const card = useRef<HTMLDivElement>(null);

  const lastP = useRef(-1);
  const update = () => {
    const o = outer.current, b = box.current, im = img.current, g = card.current?.firstElementChild as HTMLElement | null;
    if (!o || !b || !im || !g || REDUCED) return;
    const t = -o.getBoundingClientRect().top;  // px scrolled past the top of this item
    // open while it rises into view, hold while pinned, fold back before it scrolls on
    const p = ease(t < 0.25 * D ? clamp((t + 0.5 * H) / (0.25 * D + 0.5 * H)) : clamp((D - t) / (0.4 * D)));
    if (Math.abs(p - lastP.current) < 1e-4) return;  // holding (or fully closed): nothing to write this frame
    lastP.current = p;

    // FLIP: the box is laid out at its open size (W x H); scale it down onto the hero tile's slot, and counter-scale
    // the photo inside so it stays undistorted and covers the box (scale k), centred.
    const x = lerp(hx, 0, p), y = lerp(hy, 0, p), w = lerp(tile, W, p), h = lerp(tile, H, p);
    const sx = w / W, sy = h / H, k = Math.max(sx, sy);
    b.style.transform = `translate(${x}px, ${y}px) scale(${sx}, ${sy})`;
    im.style.transform = `translate(${(w - W * k) / (2 * sx)}px, ${(h - H * k) / (2 * sy)}px) scale(${k / sx}, ${k / sy})`;

    // the other tiles part around it and fade
    const kids = grid.current?.children;
    if (kids) for (let i = 0; i < kids.length; i++) {
      if (i === hero) continue;
      const e = kids[i] as HTMLElement, [dx, dy] = offsets[i];
      e.style.transform = p ? `translate3d(${dx * 0.3 * p}px, ${dy * 0.3 * p}px, 0) scale(${1 - 0.1 * p})` : "";
      e.style.opacity = String(1 - p);
    }

    // the glass panel settles in once the photo is mostly open
    const q = ease(clamp((p - 0.55) / 0.45));
    g.style.opacity = String(q);
    g.style.transform = `translateY(${(1 - q) * 28}px) scale(${0.97 + 0.03 * q})`;
    g.style.visibility = q > 0 ? "visible" : "hidden";  // no backdrop-filter work while invisible
  };

  // each tile's offset from the hero, computed once per layout instead of every frame
  const offsets = ids.map((_, i) => [(i % cols) * step - hc * step, Math.floor(i / cols) * step - hr * step]);

  useLayoutEffect(() => { lastP.current = -1; update(); }, [W, H, tile, cols, ids.length]);  // place before the first paint

  // fetch + decode the big hero photo well before it opens (a cold 1024px decode mid-animation was a ~200 ms stall)
  useEffect(() => {
    if (REDUCED) return;
    const pre = new Image();
    pre.src = api.thumb(ids[hero], 1024);
    pre.decode().catch(() => {});
  }, [ids, hero]);

  useEffect(() => {
    if (REDUCED || !outer.current) return;
    let raf = 0, on = false;

    // Catching a fast swipe: when the page crosses the middle of the hold (panel fully open) fast, jump there and freeze
    // the page (overflow: hidden) until the swipe's momentum has died out. Freezing is what stops real trackpad and
    // touch momentum: browsers don't let a page cancel a gesture's later wheel events, but a page that can't scroll
    // doesn't move. Released once wheel momentum stops arriving (or after HOLD_MS for touch, which sends none), at
    // most MAX_HOLD_MS. Speed is measured over SPEED_WINDOW ms, and only scrolls driven by a recent wheel or touch
    // count: the app's own scrollTo jumps never lock (a frame that moves JUMP px with no input since is one of those).
    // A new gesture lets go at once: a finger touching down, or wheel deltas growing again after the momentum's decay.
    const html = document.documentElement;
    const target = 0.425 * D;
    let hist: [number, number][] = [], lastT = NaN, holding = false, holdUntil = 0, hardStop = 0, at = 0;
    let lastInput = -Infinity, fresh = false;  // fresh: a wheel or touch event arrived since the last frame
    let lockedAt = 0, lastDy = 0;
    const release = () => { holding = false; html.style.overflow = ""; hist = []; lastT = NaN; };
    const hold = () => {
      const now = performance.now();
      if (now >= holdUntil || now >= hardStop) return release();
      // keep it there: the browser can still apply a few px of the swipe it had in flight after the jump
      if (Math.abs(window.scrollY - at) > 0.5) window.scrollTo({ top: at, behavior: "instant" });
      requestAnimationFrame(hold);
    };
    const lock = () => {
      const o = outer.current;
      if (!o) return;
      html.style.overflow = "hidden";
      at = window.scrollY + o.getBoundingClientRect().top + target;
      window.scrollTo({ top: at, behavior: "instant" });
      const now = performance.now();
      holding = true; holdUntil = now + HOLD_MS; hardStop = now + MAX_HOLD_MS; lockedAt = now; lastDy = Infinity;
      requestAnimationFrame(hold);
    };
    const input = (e: Event) => {
      const now = performance.now();
      lastInput = now; fresh = true;
      if (!holding) return;
      const dy = e instanceof WheelEvent ? Math.abs(e.deltaY) : 0;
      const newGesture = e.type === "touchstart" || (now - lockedAt > 150 && dy > 1.5 * lastDy + 4);
      if (e instanceof WheelEvent) lastDy = dy;
      if (newGesture) release();
      else holdUntil = Math.max(holdUntil, now + 120);  // momentum still coming
    };
    const scroll = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        const o = outer.current;
        if (o && !holding) {
          const t = -o.getBoundingClientRect().top, now = performance.now();
          const jumped = Number.isFinite(lastT) && Math.abs(t - lastT) > JUMP && !fresh;
          if (jumped) hist = [];
          hist.push([now, t]);
          while (hist.length > 2 && now - hist[0][0] > SPEED_WINDOW) hist.shift();
          const [t0, y0] = hist[0];
          const v = now > t0 ? Math.abs(t - y0) / (now - t0) : 0;
          const swipe = !jumped && now - lastInput < INPUT_MS && hist.length >= 2 && v > LOCK_SPEED;
          if (swipe && Number.isFinite(lastT) && (lastT - target) * (t - target) < 0) lock();
          else lastT = t;
        }
        fresh = false;
        update();
      });
    };
    const listeners: [string, (e: Event) => void][] = [["scroll", scroll], ...INPUTS.map((t): [string, (e: Event) => void] => [t, input])];
    // only follow the scroll while the item is near the viewport
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting === on) return;
      on = e.isIntersecting;
      for (const [type, fn] of listeners) {
        if (on) window.addEventListener(type, fn, { passive: true });
        else window.removeEventListener(type, fn);
      }
      if (on) scroll();
    }, { rootMargin: "100% 0px" });
    io.observe(outer.current);
    return () => {
      io.disconnect();
      for (const [type, fn] of listeners) window.removeEventListener(type, fn);
      cancelAnimationFrame(raf);
      if (holding) release();
    };
  }, [W, H, tile, cols, ids.length]);  // update() derives from these

  const tiles = (
    <div ref={grid} className="grid gap-1 pb-1" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
      {ids.map((id, i) => (i === hero ? (REDUCED ? null : <div key={id} className="aspect-square" />) : (
        <div key={id} className="origin-center will-change-transform"><Tile id={id} onPick={onPick} /></div>
      )))}
    </div>
  );

  if (REDUCED) {  // a static panel, then the stage's tiles as plain rows
    return (
      <>
        <section className="relative mb-1 flex items-center justify-center overflow-hidden px-5" style={{ height: Math.min(H * 0.85, 720) }}>
          <img src={api.thumb(ids[hero], 1024)} alt="" className="absolute inset-0 h-full w-full object-cover" />
          <Panel photos={photos} />
        </section>
        {tiles}
      </>
    );
  }

  return (
    <div ref={outer} className="relative" style={{ height: stageH + D }}>
      <div aria-hidden className="story-snap" style={{ top: 0.425 * D }} />{/* the middle of the hold: panel fully open */}
      <section className="sticky top-0 overflow-hidden" style={{ height: stageH }}>
        {tiles}
        <div ref={box} className="absolute left-0 top-0 overflow-hidden bg-black/5 will-change-transform dark:bg-white/5" style={{ width: W, height: H, transformOrigin: "0 0" }}>
          <img ref={img} src={api.thumb(ids[hero], 1024)} alt="" decoding="async" className="h-full w-full object-cover will-change-transform" style={{ transformOrigin: "0 0" }} />
        </div>
        <div ref={card} className="pointer-events-none absolute inset-x-0 top-0 flex items-center justify-center px-5 [&>*]:will-change-[transform,opacity]" style={{ height: H }}>
          <Panel photos={photos} />
        </div>
      </section>
    </div>
  );
}

function Panel({ photos }: { photos?: number }) {
  return (
    <Glass variant="regular" refract={false} radius={30} frost={14}
      className="w-full max-w-170 px-8 py-8 text-black/85 sm:px-12 sm:py-11 dark:text-white/90">
      <h2 className="text-balance text-[28px] font-semibold leading-tight tracking-tight sm:text-[38px]">Every photo, one sentence away.</h2>
      <ul className="mt-6 space-y-1 text-[16px] leading-snug sm:text-[19px]">
        <li>Search {photos ? photos.toLocaleString() : "thousands of"} photos in 10 ms, entirely on your device.</li>
        <li>Ask anything: dates, places, the words written in a photo.</li>
        <li>Find other photos of the same place from a single shot.</li>
        <li>Nothing leaves your device.</li>
      </ul>
      <div className="mt-9 flex items-baseline justify-between gap-4 text-[13px] font-medium">
        <span className="tracking-wide text-black/50 dark:text-white/55">Just start typing.</span>
        {/* the stage ignores pointer events so scrolling passes through; only this link takes clicks */}
        <a href={`?read=${CASE_STUDY}`}
          className="pointer-events-auto rounded-full px-1 text-[15px] text-accent underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
          Read more →
        </a>
      </div>
    </Glass>
  );
}
