import { useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent as ReactKeyboardEvent, type ReactNode } from "react";
import { keepOnScreen, placeMenu, placeSubmenu, sentence, type Box, type MenuEntry, type MenuItem, type Point } from "../photoActions";
import { nextIndex, photosLabel } from "../sidebar";
import { Glass } from "./Glass";

type Props = {
  at: Point;                  // where it opened (the pointer, or the tile's corner from the keyboard)
  entries: MenuEntry[];       // photoActions.menuEntries
  count: number;              // photos it acts on
  keyboard: boolean;          // opened from the keyboard: the first item gets focus (else the menu itself)
  onPick: (item: MenuItem) => void;                       // a plain action: App runs it and closes the menu
  onNewAlbum: (name: string) => Promise<string | null>;   // null = made (App closes the menu), else the error to show
  onPurgePlan: () => Promise<number>;                     // "Delete forever": the dry run, how many would go
  onPurge: () => void;                                    // ...and the person said yes
  onClose: (refocus: boolean) => void;                    // refocus: give focus back to the photo (keyboard closes)
};

type Panel = "menu" | "albums" | "new-album" | "purge";  // albums: the submenu shown in place (phones)

const ITEM = "flex w-full min-h-7 items-center gap-2 rounded-[7px] px-2.5 py-1 text-left outline-none pointer-coarse:min-h-11 "
  + "focus:bg-accent focus:text-white aria-expanded:bg-black/[0.07] dark:aria-expanded:bg-white/[0.12] aria-expanded:focus:bg-accent";
const DANGER_ITEM = "text-red-600 focus:bg-red-500 focus:text-white dark:text-red-400 dark:focus:text-white";
const BUTTON = "rounded-full px-3.5 py-1.5 text-[14px] font-medium outline-offset-2 focus-visible:outline-2 focus-visible:outline-accent disabled:opacity-50";
const SECONDARY = `${BUTTON} ring-1 ring-black/15 hover:bg-black/[0.05] dark:ring-white/20 dark:hover:bg-white/10`;
const PRIMARY = `${BUTTON} bg-accent text-white hover:brightness-110`;
const DANGER = `${BUTTON} bg-red-500 text-white hover:brightness-110`;
// A denser glass than the cards' (as Mac menus are): small text over any photo stays legible. The base tint is an
// inline var because .liquid-glass-regular (unlayered CSS) would beat a Tailwind background class.
const GLASS = "min-w-[224px] max-w-[min(300px,calc(100vw-16px))] p-[5px] text-[14px] text-black/85 dark:text-white/90 pointer-coarse:text-[16px] "
  + "[--menu-glass:rgb(250_250_252/0.86)] dark:[--menu-glass:rgb(40_40_44/0.86)] "
  + "transition-opacity duration-100 starting:opacity-0 motion-reduce:transition-none";
const GLASS_STYLE = { background: "var(--menu-glass)" };

/**
 * The photo menu (right-click, Shift+F10 or the menu key, or a long press on a phone): a glass panel like a Mac context
 * menu. Arrow keys move, Right/Enter opens "Add to album", Left/Escape backs out, Escape or Tab closes, and so does a
 * click anywhere else, scrolling or resizing. It opens at the pointer and flips to stay on screen; on phones the
 * album list replaces the menu instead of opening beside it. "New album…" and "Delete forever" turn the panel into a
 * small form / confirmation in place.
 */
/**
 * The lowest a menu may reach: the top of the search pill, like a Mac menu staying clear of the Dock. Chrome paints
 * the pill's input text above anything laid over it (even an opaque menu at a higher z-index), so menus never overlap it.
 */
function bottomEdge(): number {
  const pill = document.querySelector("[data-search-pill]")?.getBoundingClientRect();
  return pill && pill.height > 0 && pill.top > 160 ? Math.min(window.innerHeight, pill.top - 4) : window.innerHeight;
}

export function PhotoMenu({ at, entries, count, keyboard, onPick, onNewAlbum, onPurgePlan, onPurge, onClose }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const main = useRef<HTMLDivElement>(null);
  const subEl = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const [panel, setPanel] = useState<Panel>("menu");
  const [pos, setPos] = useState<Box | null>(null);
  const [sub, setSub] = useState<{ focus: boolean } | null>(null);  // the cascading "Add to album" submenu
  const [subPos, setSubPos] = useState<Box | null>(null);
  const [drill] = useState(() => matchMedia("(pointer: coarse)").matches || window.innerWidth < 640);
  const closeTimer = useRef(0);
  const drillByKey = useRef(false);  // the album list was opened from the keyboard: its first album gets focus
  const panelNow = useRef(panel);
  panelNow.current = panel;
  const submenu = entries.find((e) => e.kind === "submenu");

  // Place it at the point, flipped to stay on screen; when its size changes later (another panel, an error line) it
  // stays put and is only nudged back on screen, rather than jumping to the other side of the point.
  useLayoutEffect(() => {
    const el = main.current;
    if (!el) return;
    const place = () => {
      const r = el.getBoundingClientRect(), vw = window.innerWidth, vh = bottomEdge();
      setPos((p) => (p ? keepOnScreen(p, r.width, r.height, vw, vh) : placeMenu(at, r.width, r.height, vw, vh)));
    };
    place();
    const ro = new ResizeObserver(place);
    ro.observe(el);
    return () => ro.disconnect();
  }, [at]);

  useLayoutEffect(() => {
    const m = main.current, s = subEl.current, t = trigger.current;
    if (!sub || !m || !s || !t || !pos) return setSubPos(null);
    const mr = m.getBoundingClientRect(), sr = s.getBoundingClientRect(), vw = window.innerWidth, vh = bottomEdge();
    setSubPos(placeSubmenu(mr, t.getBoundingClientRect().top - 5, sr.width, sr.height, vw, vh)
      ?? { left: Math.max(8, vw - 8 - sr.width), top: Math.max(8, Math.min(mr.top, vh - 8 - sr.height)) });
  }, [sub, pos]);

  // Focus: once placed (hidden elements can't take focus), the first item from the keyboard, else the menu itself.
  const placed = pos !== null;
  useEffect(() => {
    if (!placed) return;
    if (keyboard) firstItem(main.current)?.focus();
    else main.current?.focus({ preventScroll: true });
  }, [placed]);  // only when it first appears
  useEffect(() => {
    if (sub?.focus && subPos) firstItem(subEl.current)?.focus();
  }, [sub, subPos]);
  useEffect(() => {  // phones: the album list in place of the menu; from the keyboard, focus its first album
    if (panel !== "albums") return;
    const items = main.current?.querySelectorAll<HTMLElement>("[role=menuitem]");
    if (drillByKey.current) (items?.[1] ?? items?.[0])?.focus();  // (after the back row)
    else main.current?.focus({ preventScroll: true });             // a tap: nothing highlighted yet
  }, [panel]);

  // A click elsewhere closes it; so do scrolling, resizing and leaving the window, while it's a menu (not while the
  // person types an album name: a phone's keyboard resizes the window).
  useEffect(() => {
    const outside = (e: Event) => !root.current?.contains(e.target as Node);
    const down = (e: PointerEvent) => outside(e) && onClose(false);
    const moved = (e: Event) => (panelNow.current === "menu" || panelNow.current === "albums") && outside(e) && onClose(false);
    const blur = () => onClose(false);
    window.addEventListener("pointerdown", down, true);
    window.addEventListener("scroll", moved, true);
    window.addEventListener("resize", moved);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("pointerdown", down, true);
      window.removeEventListener("scroll", moved, true);
      window.removeEventListener("resize", moved);
      window.removeEventListener("blur", blur);
      clearTimeout(closeTimer.current);
    };
  }, [onClose]);

  const openSub = (focus: boolean) => {
    clearTimeout(closeTimer.current);
    drillByKey.current = focus;
    if (drill) setPanel("albums");
    else setSub({ focus });
  };
  const closeSub = (refocus: boolean) => {
    clearTimeout(closeTimer.current);
    setSub(null);
    if (refocus) trigger.current?.focus();
  };

  const keys = (e: ReactKeyboardEvent) => {
    e.stopPropagation();  // the menu's keys are its own: not the selection's Escape, a card's, or type-to-search
    if (e.key === "Escape" || (e.key === "ArrowLeft" && (sub || panel === "albums"))) {
      e.preventDefault();
      if (sub) closeSub(true);
      else if (panel === "albums") { setPanel("menu"); requestAnimationFrame(() => trigger.current?.focus()); }
      else if (e.key === "Escape") onClose(true);
      return;
    }
    if (e.key === "Tab") { e.preventDefault(); onClose(true); return; }
    if (panel === "new-album" || panel === "purge") return;  // a form: its own keys
    const inSub = !!subEl.current?.contains(document.activeElement);
    const items = [...((inSub ? subEl.current : main.current)?.querySelectorAll<HTMLElement>("[role=menuitem]") ?? [])];
    const i = items.indexOf(document.activeElement as HTMLElement);
    if (e.key === "ArrowRight" && !inSub && items[i]?.getAttribute("aria-haspopup")) { e.preventDefault(); openSub(true); return; }
    const j = nextIndex(i, items.length, e.key);
    if (j !== null) { e.preventDefault(); items[j].focus(); }
  };

  // Pointer over an item highlights it (focus = highlight). Leaving "Add to album" for another item closes the
  // submenu after a moment, so a diagonal move toward it across other items doesn't lose it.
  const hover = (el: HTMLElement, isTrigger: boolean) => {
    if (document.activeElement !== el) el.focus({ preventScroll: true });
    if (isTrigger) { if (!drill && !sub) openSub(false); else clearTimeout(closeTimer.current); return; }
    if (sub && !subEl.current?.contains(el)) {
      clearTimeout(closeTimer.current);
      closeTimer.current = window.setTimeout(() => setSub(null), 220);
    }
  };

  const list = (es: MenuEntry[]) => es.map((e, i) => {
    if (e.kind === "separator") return <div key={i} role="separator" className="mx-2.5 my-[5px] h-px bg-black/10 dark:bg-white/15" />;
    if (e.kind === "header") return <div key={i} role="presentation" className="truncate px-2.5 pb-1 pt-1 text-[13px] font-semibold">{e.label}</div>;
    if (e.kind === "submenu") {
      return (
        <button key={i} ref={trigger} role="menuitem" tabIndex={-1} aria-haspopup="menu" aria-expanded={!!sub}
          onClick={(ev) => openSub(ev.detail === 0)} onPointerMove={(ev) => hover(ev.currentTarget, true)} className={ITEM}>
          <span className="min-w-0 flex-1 truncate">{e.label}</span>
          <Chevron />
        </button>
      );
    }
    return (
      <button key={i} role="menuitem" tabIndex={-1}
        onClick={() => (e.id === "new-album" ? (setSub(null), setPanel("new-album")) : e.id === "purge" ? setPanel("purge") : onPick(e))}
        onPointerMove={(ev) => hover(ev.currentTarget, false)} className={`${ITEM} ${e.destructive ? DANGER_ITEM : ""}`}>
        <span className="min-w-0 flex-1 truncate">{e.label}</span>
      </button>
    );
  });

  const menuLike = panel === "menu" || panel === "albums";
  const label = count > 1 ? `Actions for ${photosLabel(count)}` : "Photo actions";
  return (
    <div ref={root} onKeyDown={keys} onContextMenu={(e) => e.preventDefault()}>
      <div ref={main} role={menuLike ? "menu" : "dialog"} aria-label={panel === "albums" ? "Add to album" : label} tabIndex={-1}
        onPointerLeave={() => !sub && panel === "menu" && main.current?.focus({ preventScroll: true })}
        className="fixed z-[60] outline-none" style={{ left: pos?.left ?? 0, top: pos?.top ?? 0, visibility: pos ? "visible" : "hidden" }}>
        <Glass variant="regular" refract={false} radius={14} frost={12} className={GLASS} style={GLASS_STYLE}>
          {panel === "menu" && list(entries)}
          {panel === "albums" && submenu && (
            <>
              <button role="menuitem" tabIndex={-1} onClick={() => { setPanel("menu"); requestAnimationFrame(() => trigger.current?.focus()); }}
                onPointerMove={(ev) => hover(ev.currentTarget, false)} className={`${ITEM} font-semibold`}>
                <Chevron back /><span className="min-w-0 flex-1 truncate">Add to album</span>
              </button>
              <div role="separator" className="mx-2.5 my-[5px] h-px bg-black/10 dark:bg-white/15" />
              <Albums items={submenu.items} list={list} max="max-h-[min(360px,50vh)]" />
            </>
          )}
          {panel === "new-album" && <NewAlbumForm count={count} onCreate={onNewAlbum} onCancel={() => onClose(true)} />}
          {panel === "purge" && <PurgeConfirm load={onPurgePlan} onConfirm={onPurge} onCancel={() => onClose(true)} />}
        </Glass>
      </div>
      {sub && submenu && panel === "menu" && (
        <div ref={subEl} role="menu" aria-label="Add to album" className="fixed z-[61]"
          onPointerEnter={() => clearTimeout(closeTimer.current)}
          style={{ left: subPos?.left ?? 0, top: subPos?.top ?? 0, visibility: subPos ? "visible" : "hidden" }}>
          <Glass variant="regular" refract={false} radius={14} frost={12} className={GLASS} style={GLASS_STYLE}>
            <Albums items={submenu.items} list={list} max="max-h-[min(360px,60vh)]" />
          </Glass>
        </div>
      )}
    </div>
  );
}

/** The "Add to album" list: the albums scroll (there can be many); the separator and "New album…" stay in view below. */
function Albums({ items, list, max }: { items: MenuEntry[]; list: (es: MenuEntry[]) => ReactNode; max: string }) {
  const cut = items.map((e) => e.kind).lastIndexOf("separator");
  return (
    <>
      {cut > 0 && <div className={`${max} overflow-y-auto overscroll-contain`}>{list(items.slice(0, cut))}</div>}
      {list(cut > 0 ? items.slice(cut) : items)}
    </>
  );
}

function firstItem(el: HTMLElement | null) {
  const items = [...(el?.querySelectorAll<HTMLElement>("[role=menuitem]") ?? [])];
  return items[0] ?? null;
}

function Chevron({ back }: { back?: boolean }) {
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"
      aria-hidden className={`shrink-0 opacity-70 ${back ? "-ml-0.5 rotate-180" : "-mr-0.5"}`}>
      <path d="M4.5 2.5L8 6l-3.5 3.5" />
    </svg>
  );
}

function NewAlbumForm({ count, onCreate, onCancel }: { count: number; onCreate: (name: string) => Promise<string | null>; onCancel: () => void }) {
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => input.current?.focus(), []);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const n = name.trim();
    if (!n || busy) return;
    setBusy(true);
    setError(null);
    const err = await onCreate(n);
    if (err) { setError(sentence(err)); setBusy(false); input.current?.focus(); }
  };
  return (
    <form onSubmit={submit} className="w-[268px] max-w-full p-2">
      <label htmlFor={id} className="block px-0.5 pb-2 text-[13px] font-semibold">New album with {photosLabel(count)}</label>
      <input id={id} ref={input} value={name} onChange={(e) => setName(e.target.value)} maxLength={120} placeholder="Album name"
        autoComplete="off" enterKeyHint="done" aria-invalid={!!error || undefined} aria-describedby={error ? `${id}-error` : undefined}
        className="w-full rounded-[8px] bg-black/[0.06] px-2.5 py-1.5 text-[14px] outline-none placeholder:text-black/45 focus:ring-2 focus:ring-accent dark:bg-white/10 dark:placeholder:text-white/50 pointer-coarse:text-[16px]" />
      {error && <p id={`${id}-error`} role="alert" className="px-0.5 pt-1.5 text-[12px] leading-snug text-red-600 dark:text-red-400">{error}</p>}
      <div className="mt-2.5 flex justify-end gap-2">
        <button type="button" onClick={onCancel} className={SECONDARY}>Cancel</button>
        <button type="submit" disabled={!name.trim() || busy} className={PRIMARY}>{busy ? "Making…" : "Make album"}</button>
      </div>
    </form>
  );
}

/** "Delete forever": the dry run says how many would go; nothing happens until the person presses the red button. */
function PurgeConfirm({ load, onConfirm, onCancel }: { load: () => Promise<number>; onConfirm: () => void; onCancel: () => void }) {
  const cancel = useRef<HTMLButtonElement>(null);
  const [n, setN] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    cancel.current?.focus();
    load().then((k) => live && setN(k), (e: Error) => live && setError(e.message));
    return () => { live = false; };
  }, []);  // one dry run per opening
  return (
    <div aria-live="polite" className="w-[268px] max-w-full p-2">
      {error ? <p className="px-0.5 text-[13px] leading-snug">Couldn’t check those photos: {error}</p>
        : n === null ? <p className="px-0.5 text-[13px]">Checking…</p>
        : n === 0 ? <p className="px-0.5 text-[13px] leading-snug">Those photos aren’t in Recently deleted any more.</p>
        : (
          <>
            <p className="px-0.5 text-[14px] font-semibold">Delete {photosLabel(n)} forever?</p>
            <p className="px-0.5 pt-1 text-[13px] leading-snug">This can’t be undone.</p>
          </>
        )}
      <div className="mt-2.5 flex justify-end gap-2">
        <button ref={cancel} type="button" onClick={onCancel} className={SECONDARY}>Cancel</button>
        {!!n && <button type="button" onClick={onConfirm} className={DANGER}>Delete forever</button>}
      </div>
    </div>
  );
}
