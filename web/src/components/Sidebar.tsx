import { useEffect, useRef, useState, type DragEvent, type KeyboardEvent as ReactKeyboardEvent, type ReactNode, type Ref } from "react";
import type { Album } from "../api";
import { decodeDrag, dropEffect, isPhotoDrag, PHOTO_DRAG, type DropTarget } from "../photoActions";
import { nextIndex, photosLabel, sameView, SIDEBAR_WIDTH, type View } from "../sidebar";
import { Glass } from "./Glass";

type Props = {
  id: string;
  open: boolean;
  modal: boolean;            // narrow screens: a drawer over a dim backdrop; wide: docked beside the wall
  current: View | null;      // the highlighted item; null while a search, answer or agent reply covers the wall
  onSelect: (v: View) => void;
  onClose: () => void;       // drawer only: Escape or a backdrop click
  libraryCount?: number;
  albums: { list?: Album[]; loading: boolean; error: string | null; retry: () => void };
  trashCount?: number;
  note?: string | null;      // hosted demo sandbox: changes are private and temporary
  readHref: string;
  drop?: SidebarDrop;        // photos dragged from the wall: albums add them, Recently deleted takes them
};

/** Which items take the photos being dragged right now (none while nothing is), and what a drop does. */
export type SidebarDrop = { active: boolean; can: (t: DropTarget) => boolean; onDrop: (t: DropTarget, ids: number[]) => void };

const ROW = "flex w-full items-center gap-2.5 rounded-[10px] px-2.5 text-left outline-none min-h-9 max-lg:min-h-11 "
  + "hover:bg-black/[0.05] focus-visible:ring-2 focus-visible:ring-accent dark:hover:bg-white/[0.08] "
  + "aria-[current=page]:bg-black/[0.08] dark:aria-[current=page]:bg-white/[0.14]";

/**
 * The Photos-style sidebar: Library, the albums, Recently deleted, and the writeup link at the bottom. A frosted glass
 * panel (no refraction: it's big and it slides). The toggle lives outside, in App's top-left toolbar, so it stays put
 * whether the panel is open or closed, like the sidebar button next to a Mac window's traffic lights.
 */
export function Sidebar({ id, open, modal, current, onSelect, onClose, libraryCount, albums, trashCount, note, readHref, drop }: Props) {
  const nav = useRef<HTMLElement>(null);

  // Drawer: focus moves in (to the highlighted item, else the first), the page behind stops scrolling, and Escape
  // closes the drawer before the search bar or an open card sees the key.
  useEffect(() => {
    if (!modal || !open) return;
    const el = nav.current;
    (el?.querySelector<HTMLElement>("[aria-current=page]") ?? el?.querySelector<HTMLElement>("[data-item]"))?.focus({ preventScroll: true });
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      onClose();
    };
    window.addEventListener("keydown", key, true);
    const html = document.documentElement, overflow = html.style.overflow;
    html.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", key, true); html.style.overflow = overflow; };
  }, [modal, open, onClose]);

  // Up/Down (and Home/End) move between items, like a Mac sidebar; Tab still walks through them too.
  const arrows = (e: ReactKeyboardEvent) => {
    const items = [...(nav.current?.querySelectorAll<HTMLElement>("[data-item]") ?? [])];
    const i = nextIndex(items.indexOf(document.activeElement as HTMLElement), items.length, e.key);
    if (i === null) return;
    e.preventDefault();
    items[i].focus();
  };

  const is = (v: View) => sameView(current, v);
  const list = albums.list ?? [];

  return (
    <>
      {modal && <div aria-hidden data-open={open} onClick={onClose} className="sidebar-backdrop fixed inset-0 z-40 bg-black/30 dark:bg-black/55" />}
      <div id={id} data-open={open} role={modal ? "dialog" : undefined} aria-modal={modal ? true : undefined} aria-label={modal ? "Sidebar" : undefined}
        className={`sidebar fixed top-[max(12px,env(safe-area-inset-top))] bottom-[max(12px,env(safe-area-inset-bottom))] left-[max(12px,env(safe-area-inset-left))] ${modal ? "z-[45] w-[min(300px,calc(100vw-64px))]" : "z-30"}`}
        style={modal ? undefined : { width: SIDEBAR_WIDTH }}>
        <Glass variant="regular" refract={false} radius={22} frost={14} className="sidebar-glass h-full text-black/85 dark:text-white/90">
          <nav ref={nav} aria-label="Library and albums" onKeyDown={arrows} className="flex h-full min-h-0 flex-col text-[14px] max-lg:text-[15px]">
            <div className="h-14 shrink-0" />{/* the toolbar (sidebar button, test badge) sits here */}
            <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-2.5 pb-3">
              <ul>
                <Item icon={<LibraryIcon />} label="Library" count={libraryCount} current={is({ kind: "library" })}
                  onClick={() => onSelect({ kind: "library" })} />
              </ul>

              <h2 id={`${id}-albums`} className="px-2.5 pb-1 pt-5 text-[13px] font-semibold">Albums</h2>
              {list.length > 0 ? (
                <ul aria-labelledby={`${id}-albums`}>
                  {list.map((a) => (
                    <Item key={a.id} icon={<AlbumIcon />} label={a.name} count={a.count} current={is({ kind: "album", id: a.id })}
                      onClick={() => onSelect({ kind: "album", id: a.id })} target={{ kind: "album", id: a.id }} drop={drop} />
                  ))}
                </ul>
              ) : (
                <p className="px-2.5 py-1.5 text-[13px] leading-snug" aria-live="polite">
                  {albums.loading ? <span className="text-black/55 dark:text-white/55">Loading albums…</span>
                    : albums.error ? <>Couldn’t load albums. <button onClick={albums.retry} title={albums.error} className="rounded font-medium text-accent outline-none focus-visible:ring-2 focus-visible:ring-accent">Try again</button></>
                    : "No albums yet. Ask the agent to make one."}
                </p>
              )}
              {note && <p className="px-2.5 pt-2 text-[12px] leading-snug text-black/55 dark:text-white/55">{note}</p>}

              <div className="mx-2.5 my-3 h-px bg-black/10 dark:bg-white/10" />
              <ul>
                <Item icon={<TrashIcon />} label="Recently deleted" count={trashCount || undefined} current={is({ kind: "trash" })}
                  onClick={() => onSelect({ kind: "trash" })} target={TRASH} drop={drop} />
              </ul>
            </div>
            <div className="shrink-0 px-2.5 pb-2.5">
              <a data-item href={readHref} className={ROW}>
                <Icon><BookIcon /></Icon>
                <span className="min-w-0 flex-1 truncate font-semibold">Read more</span>
              </a>
            </div>
          </nav>
        </Glass>
      </div>
    </>
  );
}

const TRASH: DropTarget = { kind: "trash" };

type ItemProps = { icon: ReactNode; label: string; count?: number; current: boolean; onClick: () => void; target?: DropTarget; drop?: SidebarDrop };

/** A sidebar row; with a drop `target`, photos dragged from the wall can be dropped on it (it lights up in the accent). */
function Item({ icon, label, count, current, onClick, target, drop }: ItemProps) {
  const [over, setOver] = useState(false);
  useEffect(() => { if (!drop?.active) setOver(false); }, [drop?.active]);  // the drag ended elsewhere (Escape, a miss)
  const takes = (e: DragEvent) => !!target && !!drop && isPhotoDrag(e.dataTransfer.types) && drop.can(target);
  const enter = (e: DragEvent) => {
    if (!takes(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = dropEffect(target!);
    setOver(true);
  };
  return (
    <li>
      <button data-item onClick={onClick} aria-current={current ? "page" : undefined} data-drop={over || undefined}
        onDragEnter={enter} onDragOver={enter}
        onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOver(false); }}
        onDrop={(e) => {
          setOver(false);
          if (!takes(e)) return;
          e.preventDefault();
          e.stopPropagation();  // not also App's "drop a photo to search by it"
          const ids = decodeDrag(e.dataTransfer.getData(PHOTO_DRAG));
          if (ids) drop!.onDrop(target!, ids);
        }}
        className={`${ROW} group data-[drop]:bg-accent! data-[drop]:text-white`}>
        <Icon>{icon}</Icon>
        <span className="min-w-0 flex-1 truncate">{label}</span>
        {count !== undefined && (
          <>
            <span aria-hidden className="shrink-0 text-[12px] tabular-nums text-black/55 group-data-[drop]:text-white/85 dark:text-white/55">{count.toLocaleString("en-US")}</span>
            <span className="sr-only">, {photosLabel(count)}</span>
          </>
        )}
      </button>
    </li>
  );
}

/** The sidebar button: plain on the open panel; a small glass disc while it floats over the photos. */
export function SidebarToggle({ ref, open, controls, onClick }: { ref?: Ref<HTMLButtonElement>; open: boolean; controls: string; onClick: () => void }) {
  return (
    <button ref={ref} onClick={onClick} aria-label="Sidebar" aria-expanded={open} aria-controls={controls}
      title={open ? "Hide sidebar" : "Show sidebar"}
      className={`grid size-9 shrink-0 place-items-center rounded-full text-black/75 outline-none focus-visible:ring-2 focus-visible:ring-accent dark:text-white/85 ${open
        ? "hover:bg-black/[0.06] dark:hover:bg-white/10"
        : "liquid-glass liquid-glass-regular backdrop-blur-xl hover:brightness-105"}`}>
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
        <rect x="3" y="4.5" width="18" height="15" rx="3" /><path d="M9.5 4.5v15" /><path d="M5.6 8.2h1.6M5.6 10.9h1.6M5.6 13.6h1.6" />
      </svg>
    </button>
  );
}

// ---------------------------------------------------------------- icons (SF Symbols-like line art, in the accent color)

function Icon({ children }: { children: ReactNode }) {
  return (
    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"
      className="shrink-0 text-accent group-data-[drop]:text-white" aria-hidden>
      {children}
    </svg>
  );
}

const LibraryIcon = () => (
  <>
    <path d="M6.5 8V5.2A2.2 2.2 0 0 1 8.7 3h10.6a2.2 2.2 0 0 1 2.2 2.2v7.6a2.2 2.2 0 0 1-2.2 2.2h-1.8" />
    <rect x="2.5" y="8" width="15" height="12.5" rx="2.2" />
    <path d="M2.8 18l4.1-4.1a1.2 1.2 0 0 1 1.7 0l5.2 5.2" /><circle cx="13" cy="12" r="1.3" />
  </>
);
const AlbumIcon = () => (
  <><rect x="3" y="9" width="18" height="12" rx="2.5" /><path d="M5.5 6.2h13M8 3.4h8" /></>
);
const TrashIcon = () => (
  <>
    <path d="M4 6.5h16" /><path d="M9.5 6.5V4.8a1.3 1.3 0 0 1 1.3-1.3h2.4a1.3 1.3 0 0 1 1.3 1.3v1.7" />
    <path d="M6 6.5l.9 12.3a2 2 0 0 0 2 1.9h6.2a2 2 0 0 0 2-1.9L18 6.5" /><path d="M10 10.5v6M14 10.5v6" />
  </>
);
const BookIcon = () => (
  <>
    <path d="M5 19.5V5a2 2 0 0 1 2-2h12v14.5H7a2 2 0 0 0-2 2Z" /><path d="M5 19.5A1.5 1.5 0 0 0 6.5 21H19v-3.5" /><path d="M9 7.5h6M9 10.5h4" />
  </>
);
