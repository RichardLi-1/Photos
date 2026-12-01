// The photo menu and drag and drop, minus React and the DOM (components/PhotoMenu.tsx, Tile.tsx, Sidebar.tsx and
// PhotoActions.tsx render them): what a photo's menu offers in each view, which sidebar items take a drop, what a
// selection holds, where a menu goes so it stays on screen, and running a change against the tools API with its
// undo. Type-only imports (the API client is passed in), so tests/photoActions.test.ts loads it straight into node.
import type { api as Api } from "./api";
import type { View } from "./sidebar";

export type AlbumRef = { id: number; name: string };

/** sidebar.ts photosLabel (repeated: a runtime import between src modules would need a file extension under node). */
const photosLabel = (n: number) => `${n.toLocaleString("en-US")} ${n === 1 ? "photo" : "photos"}`;

// ---------------------------------------------------------------- the menu

export type ActionId = "open" | "similar" | "place" | "add" | "new-album" | "remove" | "trash" | "restore" | "purge";
export type MenuItem = { kind: "item"; id: ActionId; label: string; album?: AlbumRef; destructive?: boolean };
export type MenuEntry =
  | MenuItem
  | { kind: "submenu"; label: string; items: MenuEntry[] }
  | { kind: "separator" }
  | { kind: "header"; label: string };

const SEP: MenuEntry = { kind: "separator" };
const item = (id: ActionId, label: string, extra: Partial<MenuItem> = {}): MenuItem => ({ kind: "item", id, label, ...extra });

/**
 * The menu for `count` photos (the one right-clicked, or the selection it's part of) in a view. One photo can be
 * opened or searched from; any number can be added to an album, and moved to Recently deleted, or, in Recently deleted,
 * restored or deleted forever. An album's own menu also takes photos out of it (and doesn't offer to add them to it).
 */
export function menuEntries(view: View, count: number, albums: readonly AlbumRef[] = []): MenuEntry[] {
  const out: MenuEntry[] = count > 1
    ? [{ kind: "header", label: photosLabel(count) }]
    : [item("open", "Open"), item("similar", "More like this"), item("place", "Same place"), SEP];
  if (view.kind === "trash") return [...out, item("restore", "Restore"), item("purge", "Delete forever", { destructive: true })];
  const others = albums.filter((a) => !(view.kind === "album" && a.id === view.id));
  out.push({ kind: "submenu", label: "Add to album", items: [
    ...others.map((a) => item("add", a.name, { album: { id: a.id, name: a.name } })),
    ...(others.length ? [SEP] : []),
    item("new-album", "New album…"),
  ] });
  if (view.kind === "album") out.push(item("remove", "Remove from album"));
  out.push(SEP, item("trash", "Move to Recently deleted"));
  return out;
}

// ---------------------------------------------------------------- placement

export type Point = { x: number; y: number };
export type Box = { left: number; top: number };

/** A menu of size w x h opened at (x, y): below and to the right of the point, flipped to whichever side has room,
 *  and kept `m` px inside a vw x vh viewport whatever happens. */
export function placeMenu({ x, y }: Point, w: number, h: number, vw: number, vh: number, m = 8): Box {
  const along = (p: number, size: number, max: number) =>
    p + size <= max - m ? p : p - size >= m ? p - size : Math.max(m, Math.min(p, max - m - size));
  return { left: along(x, w, vw), top: along(y, h, vh) };
}

/** A panel already on screen whose size changed (another panel in the menu): it stays where it is, only moved as far
 *  as it must to stay `m` px inside the viewport. */
export function keepOnScreen(b: Box, w: number, h: number, vw: number, vh: number, m = 8): Box {
  return { left: Math.max(m, Math.min(b.left, vw - m - w)), top: Math.max(m, Math.min(b.top, vh - m - h)) };
}

/** A submenu beside its parent panel (`parent`: the panel's left/right edges, `top`: the row it opens from): to the
 *  right if it fits, else to the left; null when neither side fits (a phone): show it in place of the menu instead. */
export function placeSubmenu(parent: { left: number; right: number }, top: number, w: number, h: number, vw: number, vh: number,
  m = 8): Box | null {
  const t = Math.max(m, Math.min(top, vh - m - h));
  if (parent.right + w <= vw - m) return { left: parent.right, top: t };
  if (parent.left - w >= m) return { left: parent.left - w, top: t };
  return null;
}

// ---------------------------------------------------------------- selection

/** Cmd/Ctrl-click toggles a photo; Shift-click selects the run from the last clicked photo, in wall order. */
export type Selection = { ids: ReadonlySet<number>; anchor: number | null };
export const NO_SELECTION: Selection = { ids: new Set(), anchor: null };

/** The new selection after a click with these modifiers, or null for a plain click (that opens the photo). */
export function clickSelection(s: Selection, id: number, mods: { toggle: boolean; range: boolean }, order: readonly number[]): Selection | null {
  if (mods.range && s.anchor !== null) {
    const a = order.indexOf(s.anchor), b = order.indexOf(id);
    if (a >= 0 && b >= 0) {
      const run = order.slice(Math.min(a, b), Math.max(a, b) + 1);
      return { ids: new Set([...(mods.toggle ? s.ids : []), ...run]), anchor: s.anchor };
    }
  }
  if (!mods.toggle && !mods.range) return null;
  const ids = new Set(s.ids);
  if (ids.has(id)) ids.delete(id); else ids.add(id);
  return { ids, anchor: id };
}

/** The photos an action on `id` applies to: the whole selection (in wall order) if `id` is part of it, else just `id`. */
export function targetIds(id: number, selected: ReadonlySet<number>, order: readonly number[]): number[] {
  if (!selected.has(id)) return [id];
  const seen = new Set<number>(), out: number[] = [];
  for (const x of [...order, ...selected]) if (selected.has(x) && !seen.has(x)) { seen.add(x); out.push(x); }
  return out;
}

// ---------------------------------------------------------------- drag and drop

/** Our drag data: the dragged photo ids as JSON. A private type, so other pages and apps never take the drop. */
export const PHOTO_DRAG = "application/x-photosearch-photos";
export const MAX_DRAG = 1000;

export type DropTarget = { kind: "album"; id: number } | { kind: "trash" };
export type Drag = { ids: readonly number[]; from: View };

export const encodeDrag = (ids: readonly number[]) => JSON.stringify(ids);

/** The ids in a drop, or null for anything else (only positive integers, de-duplicated, at most MAX_DRAG). */
export function decodeDrag(s: string | null | undefined): number[] | null {
  let v: unknown;
  try { v = JSON.parse(s ?? ""); } catch { return null; }
  if (!Array.isArray(v) || !v.length || v.length > MAX_DRAG || !v.every((x) => Number.isSafeInteger(x) && x > 0)) return null;
  return [...new Set(v as number[])];
}

/** Is this drag ours (photos from the wall), going by DataTransfer.types (the data itself is unreadable until drop)? */
export const isPhotoDrag = (types: ArrayLike<string> | undefined | null) => !!types && Array.from(types).includes(PHOTO_DRAG);

/** Albums take photos from anywhere but themselves; Recently deleted takes any photo not already in it. Nothing is
 *  dragged out of Recently deleted (its photos can't go in an album until they're restored). */
export function canDrop(t: DropTarget, d: Drag | null): boolean {
  if (!d || !d.ids.length || d.from.kind === "trash") return false;
  return t.kind === "trash" || !(d.from.kind === "album" && d.from.id === t.id);
}

/** The cursor a drop target shows: albums add a copy, Recently deleted moves the photos there. */
export const dropEffect = (t: DropTarget): "copy" | "move" => (t.kind === "trash" ? "move" : "copy");

/** The change a drop makes, or null (an album that isn't in the list any more). */
export function dropOp(t: DropTarget, ids: number[], albums: readonly AlbumRef[] = []): Op | null {
  if (t.kind === "trash") return { kind: "trash", ids };
  const a = albums.find((x) => x.id === t.id);
  return a ? { kind: "add", album: { id: a.id, name: a.name }, ids } : null;
}

// ---------------------------------------------------------------- changes

export type Op =
  | { kind: "add"; album: AlbumRef; ids: number[] }
  | { kind: "create"; name: string; ids: number[] }
  | { kind: "remove"; album: AlbumRef; ids: number[] }
  | { kind: "delete-album"; album: AlbumRef }
  | { kind: "trash"; ids: number[] }
  | { kind: "restore"; ids: number[] }
  | { kind: "purge"; steps: { ids: number[]; token: string }[] };

/** Does this change take photos off the wall showing `view` (so the selection goes)? Taking photos out of an album only
 *  does when that album is on the wall (not, say, the undo of an add made from the library). */
export const takesPhotosAway = (op: Op, view: View) => op.kind === "trash" || op.kind === "restore" || op.kind === "purge"
  || (op.kind === "remove" && view.kind === "album" && view.id === op.album.id);

const q = (name: string) => `“${name}”`;

/** The toast after a change: `n` photos changed (`n` = 0: nothing needed doing). */
export function doneText(op: Op, n: number): string {
  switch (op.kind) {
    case "add": return n ? `Added ${photosLabel(n)} to ${q(op.album.name)}` : `Already in ${q(op.album.name)}`;
    case "create": return n ? `Made ${q(op.name)} with ${photosLabel(n)}` : `Made ${q(op.name)}`;
    case "remove": return n ? `Removed ${photosLabel(n)} from ${q(op.album.name)}` : `Not in ${q(op.album.name)}`;
    case "delete-album": return `Deleted the album ${q(op.album.name)}`;
    case "trash": return n ? `Moved ${photosLabel(n)} to Recently deleted` : "Already in Recently deleted";
    case "restore": return n ? `Restored ${photosLabel(n)}` : "Nothing to restore";
    case "purge": return n ? `Deleted ${photosLabel(n)} forever` : "Nothing to delete";
  }
}

/** The toast when a change fails. */
export function failText(op: Op, message: string): string {
  const what = {
    add: `add to ${op.kind === "add" ? q(op.album.name) : "the album"}`,
    create: "make the album",
    remove: `remove from ${op.kind === "remove" ? q(op.album.name) : "the album"}`,
    "delete-album": "delete the album",
    trash: "move to Recently deleted",
    restore: "restore",
    purge: "delete forever",
  }[op.kind];
  return `Couldn’t ${what}: ${message}`;
}

export const sentence = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

export const TRASH_REASON = "Moved by you";
/** The tools' per-call caps (photosearch/tools.py MAX_TRASH, MAX_ALBUM_BATCH, MAX_PURGE). */
const TRASH_BATCH = 200, ALBUM_BATCH = 1000, PURGE_BATCH = 500;

export type Done = { n: number; text: string; undo?: Op; made?: AlbumRef };  // made: the album a "create" made

export function chunks<T>(xs: readonly T[], size: number): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < xs.length; i += size) out.push(xs.slice(i, i + size));
  return out;
}

/** The parts of api.ts a change uses (a parameter, so tests can watch the calls). */
export type OpsClient = Pick<typeof Api, "albumAdd" | "albumCreate" | "albumRemove" | "albumDelete" | "trashPhotos" | "restorePhotos" | "purgePreview" | "purge">;

/** Run a change; say what it did and how to undo it: an add is undone by taking out exactly the photos it put in, a
 *  move to Recently deleted by restoring them, a new album by deleting it. Destructive tools go dry run ->
 *  confirm_token -> real run (api.ts `confirmed`); "Delete forever" (purgePlan first) has no undo. */
export async function perform(op: Op, api: OpsClient): Promise<Done> {
  const done = (n: number, undo?: Op): Done => ({ n, text: doneText(op, n), undo });
  switch (op.kind) {
    case "add": {
      const added: number[] = [];
      let n = 0;
      for (const ids of chunks(op.ids, ALBUM_BATCH)) {
        const r = await api.albumAdd(op.album.id, ids);
        n += r.added;
        // an older server without added_ids: only when nothing was already there do we know which went in
        added.push(...(r.added_ids ?? (r.already_in_album === 0 ? ids.filter((i) => !skipped(r).has(i)) : [])));
      }
      return done(n, added.length ? { kind: "remove", album: op.album, ids: added } : undefined);
    }
    case "create": {
      const [first = [], ...rest] = chunks(op.ids, ALBUM_BATCH);
      const r = await api.albumCreate(op.name, first);
      let n = r.added;
      for (const ids of rest) n += (await api.albumAdd(r.album.id, ids)).added;
      return { ...done(n, { kind: "delete-album", album: r.album }), made: r.album };
    }
    case "remove": {
      const gone: number[] = [];
      for (const ids of chunks(op.ids, ALBUM_BATCH)) gone.push(...(await api.albumRemove(op.album.id, ids)).photo_ids);
      return done(gone.length, gone.length ? { kind: "add", album: op.album, ids: gone } : undefined);
    }
    case "delete-album": {
      await api.albumDelete(op.album.id);
      return done(1);
    }
    case "trash": {
      const moved: number[] = [];
      for (const ids of chunks(op.ids, TRASH_BATCH)) moved.push(...(await api.trashPhotos(ids, TRASH_REASON)).photo_ids);
      return done(moved.length, moved.length ? { kind: "restore", ids: moved } : undefined);
    }
    case "restore": {
      const back: number[] = [];
      for (const ids of chunks(op.ids, TRASH_BATCH)) back.push(...(await api.restorePhotos(ids)).photo_ids);
      return done(back.length, back.length ? { kind: "trash", ids: back } : undefined);
    }
    case "purge": {
      let n = 0;
      for (const s of op.steps) n += (await api.purge(s.ids, s.token)).purged ?? 0;
      return done(n);
    }
  }
}

/** "Delete forever", step one: the dry runs. `n` photos would go; `op` carries their confirm tokens for step two. */
export async function purgePlan(ids: number[], api: OpsClient): Promise<{ n: number; op: Op & { kind: "purge" } }> {
  const steps: { ids: number[]; token: string }[] = [];
  let n = 0;
  for (const part of chunks(ids, PURGE_BATCH)) {
    const r = await api.purgePreview(part);
    n += r.would_purge ?? r.photo_ids.length;
    if (r.confirm_token) steps.push({ ids: part, token: r.confirm_token });  // the real run repeats exactly this call
  }
  return { n, op: { kind: "purge", steps } };
}

const skipped = (r: { skipped_missing?: number[]; skipped_trashed?: number[] }) =>
  new Set([...(r.skipped_missing ?? []), ...(r.skipped_trashed ?? [])]);
