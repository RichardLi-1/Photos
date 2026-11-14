import { createContext, useContext, useRef, useState, type DragEvent, type MouseEvent } from "react";
import { api } from "../api";
import type { Point } from "../photoActions";

export const GAP = 4;

export type Pick = (id: number, rect: DOMRect) => void;

/**
 * What a tile can do besides open: be part of the selection, open the photo menu, be dragged onto the sidebar. App
 * provides it around the wall, so every tile has it, the story stage's included; without it a tile only opens.
 */
export type TileActions = {
  selected: ReadonlySet<number>;
  dragging: ReadonlySet<number>;  // being dragged right now: shown dimmed, as the Mac does
  draggable: boolean;             // false on touch-first devices (a long press opens the menu) and in Recently deleted
  /** A click with Cmd/Ctrl/Shift: changes the selection and returns true (the photo doesn't open). */
  select: (id: number, e: MouseEvent) => boolean;
  /** Open the photo menu at a point, or (from the keyboard: `at` null) beside the tile, with its first item focused. */
  menu: (id: number, at: Point | null, tile: HTMLElement) => void;
  dragStart: (id: number, e: DragEvent, img: HTMLImageElement | null) => void;
  dragEnd: () => void;
};
export const TileActionsContext = createContext<TileActions | null>(null);

const LONG_PRESS_MS = 500;  // touch: hold this long (without moving SLOP px) for the menu
const SLOP = 10;

export function Tile({ id, onPick, verified, last }: { id: number; onPick: Pick; verified?: boolean; last?: boolean }) {
  const [loaded, setLoaded] = useState(false);
  const act = useContext(TileActionsContext);
  const img = useRef<HTMLImageElement>(null);
  const press = useRef<{ timer: number; x: number; y: number } | null>(null);
  const swallow = useRef(false);  // the click (or contextmenu) that follows a long press that already opened the menu
  const selected = !!act?.selected.has(id);

  const cancelPress = () => {
    if (press.current) clearTimeout(press.current.timer);
    press.current = null;
  };

  return (
    <button data-photo={id} draggable={act?.draggable || undefined}
      onClick={(e) => {
        if (swallow.current) { swallow.current = false; return; }
        if (act?.select(id, e)) return;
        onPick(id, e.currentTarget.getBoundingClientRect());
      }}
      onContextMenu={(e) => {
        if (!act) return;
        e.preventDefault();
        const touch = !!press.current;  // Android's own long-press menu event: ours is the same gesture
        cancelPress();
        if (swallow.current) return;    // our long press got there first
        if (touch) swallow.current = true;
        const r = e.currentTarget.getBoundingClientRect();
        const atPointer = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
        act.menu(id, atPointer ? { x: e.clientX, y: e.clientY } : null, e.currentTarget);  // else: the menu key
      }}
      onKeyDown={(e) => {
        if (!act || !(e.key === "ContextMenu" || (e.shiftKey && e.key === "F10"))) return;
        e.preventDefault();
        act.menu(id, null, e.currentTarget);
      }}
      onPointerDown={(e) => {
        swallow.current = false;
        if (!act || e.pointerType !== "touch") return;
        cancelPress();
        const el = e.currentTarget, x = e.clientX, y = e.clientY;
        press.current = { x, y, timer: window.setTimeout(() => {
          press.current = null;
          swallow.current = true;
          navigator.vibrate?.(8);
          act.menu(id, { x, y }, el);
        }, LONG_PRESS_MS) };
      }}
      onPointerMove={(e) => {
        const p = press.current;
        if (p && Math.hypot(e.clientX - p.x, e.clientY - p.y) > SLOP) cancelPress();
      }}
      onPointerUp={cancelPress} onPointerCancel={cancelPress}
      onDragStart={(e) => act?.dragStart(id, e, img.current)}
      onDragEnd={() => act?.dragEnd()}
      className={`group relative block aspect-square w-full touch-manipulation select-none overflow-hidden bg-black/5 [-webkit-touch-callout:none] dark:bg-white/5 ${act?.dragging.has(id) ? "opacity-40" : ""}`}>
      <img ref={img} src={api.thumb(id)} loading="lazy" decoding="async" alt="" draggable={false} onLoad={() => setLoaded(true)}
        className={`h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03] ${loaded ? "tile-img" : "opacity-0"}`} />
      {selected && (
        <>
          {/* a blue outline, as in Photos on the Mac (a white hairline inside keeps it visible on blue photos) */}
          <span aria-hidden className="pointer-events-none absolute inset-0 ring-[3px] ring-inset ring-accent" />
          <span aria-hidden className="pointer-events-none absolute inset-[3px] ring-1 ring-inset ring-white/80" />
          <span className="sr-only">Selected</span>
        </>
      )}
      {verified && (
        // bottom corner, away from the blurred top/side edges (mirrored on the last column)
        <span title="Checked by the on-device model" aria-label="verified"
          className={`absolute bottom-2 ${last ? "left-2" : "right-2"} grid size-6 place-items-center rounded-full bg-accent text-[13px] font-semibold text-white shadow-[0_1px_4px_rgb(0_0_0/0.35)] ring-1 ring-white/70`}>
          ✓
        </span>
      )}
    </button>
  );
}

export function Row({ ids, cols, onPick, verified }: { ids: number[]; cols: number; onPick: Pick; verified?: Set<number> }) {
  return (
    <div className="grid gap-1 pb-1" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
      {ids.map((id, i) => <Tile key={id} id={id} onPick={onPick} verified={verified?.has(id)} last={i === cols - 1} />)}
    </div>
  );
}
