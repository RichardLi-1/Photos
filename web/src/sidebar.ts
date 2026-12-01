// The sidebar's pure logic (components/Sidebar.tsx renders it): which view the wall shows, whether the sidebar is
// open, keyboard movement between its items, and the short texts it shows. No React or DOM here, so it is unit-tested.
import type { AgentReply, Demo } from "./api";
import type { Done, Op } from "./photoActions";

/** What the wall shows when no search, answer or agent reply is on top of it. */
export type View = { kind: "library" } | { kind: "album"; id: number } | { kind: "trash" };

export const LIBRARY: View = { kind: "library" };

export function sameView(a: View | null, b: View | null): boolean {
  if (!a || !b) return false;
  return a.kind === b.kind && (a.kind !== "album" || a.id === (b as { id: number }).id);
}

// ---------------------------------------------------------------- open / closed

/** Wide screens dock the sidebar beside the wall; narrower ones show it as a drawer over a dim backdrop. */
export const WIDE_QUERY = "(min-width: 1024px)";
export const SIDEBAR_WIDTH = 240;  // px, docked
export const SIDEBAR_MARGIN = 12;  // px between the panel and the window edge, and between the panel and the wall

/** Two separate memories: docked is a preference (on by default, kept across visits); the drawer always starts closed. */
export type Open = { docked: boolean; drawer: boolean };
export type OpenAction = { type: "toggle"; wide: boolean } | { type: "close" } | { type: "picked"; wide: boolean };

export const initialOpen = (dockedPref = true): Open => ({ docked: dockedPref, drawer: false });

export function openReducer(s: Open, a: OpenAction): Open {
  switch (a.type) {
    case "toggle": return a.wide ? { ...s, docked: !s.docked } : { ...s, drawer: !s.drawer };
    case "close": return s.drawer ? { ...s, drawer: false } : s;          // Escape / backdrop: only the drawer closes
    case "picked": return !a.wide && s.drawer ? { ...s, drawer: false } : s;  // choosing an item closes the drawer, never the docked panel
  }
}

export const isOpen = (s: Open, wide: boolean) => (wide ? s.docked : s.drawer);

/** Left inset of the wall and the search bar: the docked panel plus a margin on each side, else nothing. */
export const wallInset = (s: Open, wide: boolean) => (wide && s.docked ? SIDEBAR_WIDTH + 2 * SIDEBAR_MARGIN : 0);

// ---------------------------------------------------------------- keyboard

/** Arrow keys move between sidebar items (wrapping), Home/End jump to the ends; null for any other key. */
export function nextIndex(i: number, n: number, key: string): number | null {
  if (n <= 0) return null;
  switch (key) {
    case "ArrowDown": return i < 0 ? 0 : (i + 1) % n;
    case "ArrowUp": return i < 0 ? n - 1 : (i - 1 + n) % n;
    case "Home": return 0;
    case "End": return n - 1;
    default: return null;
  }
}

// ---------------------------------------------------------------- data

/** Offset of the next page for a paged listing, or undefined once everything is loaded (or a page came back empty). */
export function nextOffset(pageSizes: number[], total: number): number | undefined {
  const loaded = pageSizes.reduce((a, b) => a + b, 0);
  return loaded < total && pageSizes[pageSizes.length - 1] !== 0 ? loaded : undefined;
}

/** Query keys whose data an agent change can make stale. ["search"] and ["browse"] because trashed photos drop out. */
export const LIBRARY_KEYS = [["search"], ["browse"], ["albums"], ["album"], ["trash"]] as const;

const MUTATING = new Set(["create_album", "add_to_album", "remove_from_album", "rename_album", "delete_album",
  "trash_photos", "restore_photos", "purge_trash"]);

const ran = (s: AgentReply["steps"][number]) => s.status === "done" || s.status === "partial";

/** Did this agent reply change the library? Confirm/undo always may; a typed message did if it ran a mutating tool. */
export function changedLibrary(reply: AgentReply, mutates: boolean): boolean {
  return mutates || !!reply.undo || reply.steps.some((s) => MUTATING.has(s.tool) && ran(s));
}

type AlbumState = { id: number; name: string; count: number };

/** The album as an agent reply leaves it, or null. "Make an album" and "add … to" read it back after the change, so
 *  results.album is already the new state, a whole round trip before a refetch of /api/albums could say so. A read
 *  that came before a change in the same reply (a rename) is old, so it doesn't count. */
export function albumAfter(reply: AgentReply): AlbumState | null {
  const a = reply.results?.view === "album" ? reply.results.album : undefined;
  if (!a) return null;
  let read = -1, change = -1;
  reply.steps.forEach((s, i) => {
    if (s.tool === "get_album" && s.status === "done") read = i;
    else if (MUTATING.has(s.tool) && ran(s)) change = i;
  });
  return read > change ? a : null;
}

/** list_albums's order (photosearch/tools.py): by name, ASCII case folded like SQLite's NOCASE, then id. */
const fold = (s: string) => s.replace(/[A-Z]/g, (c) => c.toLowerCase());
const byName = (a: AlbumState, b: AlbumState) => {
  const x = fold(a.name), y = fold(b.name);
  return x < y ? -1 : x > y ? 1 : a.id - b.id;
};

/** The sidebar's albums with one album's new state written in, where the server will list it (undefined while the
 *  list hasn't loaded: the refetch fills it). The refetch that follows every change still has the last word. */
export function upsertAlbum<T extends AlbumState & { cover: number | null }>(list: readonly T[] | undefined, a: AlbumState): T[] | undefined {
  if (!list) return undefined;
  const old = list.find((x) => x.id === a.id);
  const next = { ...old, cover: old?.cover ?? null, ...a } as T;
  const rest = list.filter((x) => x.id !== a.id);  // the others keep the server's order; only this one moves
  const at = rest.findIndex((x) => byName(x, next) > 0);
  return at < 0 ? [...rest, next] : [...rest.slice(0, at), next, ...rest.slice(at)];
}

/** What a change from the photo menu or a drop (photoActions.ts perform) does to the sidebar's albums, shown as soon
 *  as it's done; undefined leaves the list to the refetch (trash and restore change counts we can't see from here). */
export function albumsAfter<T extends AlbumState & { cover: number | null }>(list: readonly T[] | undefined, op: Op, done: Done): T[] | undefined {
  const grow = (id: number, by: number) => {
    const a = list?.find((x) => x.id === id);
    return a && upsertAlbum(list, { id, name: a.name, count: Math.max(0, a.count + by) });
  };
  switch (op.kind) {
    case "create": return done.made && upsertAlbum(list, { ...done.made, count: done.n });
    case "add": return grow(op.album.id, done.n);
    case "remove": return grow(op.album.id, -done.n);
    case "delete-album": return list?.filter((x) => x.id !== op.album.id);
    default: return undefined;
  }
}

// ---------------------------------------------------------------- text

export const photosLabel = (n: number) => `${n.toLocaleString("en-US")} ${n === 1 ? "photo" : "photos"}`;

/** The quiet line above the search bar while an album or Recently deleted is on the wall. */
export function viewStatus(v: { kind: View["kind"]; name?: string; total?: number; loading?: boolean; error?: string | null }): string | null {
  if (v.kind === "library") return null;
  const label = v.kind === "trash" ? "Recently deleted" : v.name || "This album";
  if (v.error) return `Couldn’t load ${v.kind === "trash" ? "Recently deleted" : v.name ? v.name : "this album"}: ${v.error}`;
  if (v.loading || v.total === undefined) return `${label} · loading…`;
  if (v.total === 0) return v.kind === "trash" ? "Recently deleted is empty" : `${label} is empty`;
  return `${label} · ${photosLabel(v.total)}`;
}

/** Hosted demo with a per-visitor sandbox: say, once and quietly, that changes are private and temporary. */
export function sandboxNote(demo: Demo | undefined): string | null {
  if (!demo?.agent_writes) return null;
  const m = demo.sandbox_minutes;
  const when = typeof m === "number" && m > 0 ? (m === 1 ? "1 minute" : `${Math.round(m)} minutes`) : "a while";
  return `Changes you make here are only visible to you and reset after ${when}.`;
}
