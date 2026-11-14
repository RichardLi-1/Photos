// The sidebar's pure logic (components/Sidebar.tsx renders it): which view the wall shows, whether the sidebar is
// open, keyboard movement between its items, and the short texts it shows. No React or DOM here, so it is unit-tested.
import type { AgentReply, Demo } from "./api";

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

/** Did this agent reply change the library? Confirm/undo always may; a typed message did if it ran a mutating tool. */
export function changedLibrary(reply: AgentReply, mutates: boolean): boolean {
  return mutates || !!reply.undo || reply.steps.some((s) => MUTATING.has(s.tool) && (s.status === "done" || s.status === "partial"));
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
