import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, type Album } from "../api";
import {
  canDrop, clickSelection, dropOp, encodeDrag, failText, MAX_DRAG, menuEntries, NO_SELECTION, perform, PHOTO_DRAG, purgePlan,
  takesPhotosAway, targetIds, type Drag, type MenuItem, type Op, type Point, type Selection,
} from "../photoActions";
import { albumsAfter, LIBRARY_KEYS, photosLabel, type View } from "../sidebar";
import { dragGhost } from "./dragGhost";
import { PhotoMenu } from "./PhotoMenu";
import type { SidebarDrop } from "./Sidebar";
import type { TileActions } from "./Tile";
import { Toast, type ToastData } from "./Toast";

type Props = {
  order: number[];        // the photos on the wall, in order (Shift-click runs; what a multi-photo action covers)
  view: View;             // what the wall is: an album, Recently deleted, or the library (also under any search)
  albums?: Album[];       // for "Add to album" and drops
  onOpen: (id: number, rect: DOMRect) => void;
  onSimilar: (id: number, place: boolean) => void;
  resetOn: readonly unknown[];  // a new search / view: the selection and any open menu go
};

type Menu = { key: number; id: number; ids: number[]; view: View; tile: HTMLElement; at: Point; keyboard: boolean };

const TOUCH_FIRST = "(hover: none) and (pointer: coarse)";  // phones and tablets: a long press opens the menu, no dragging

/**
 * Apple Photos-like direct changes on the wall: Cmd/Ctrl/Shift-click selection, the photo menu, dragging photos onto
 * the sidebar's albums or Recently deleted, and a toast with Undo after every change. Returns what App renders:
 * the tiles' context, the sidebar's drop handling, the menu, the toast, a live-region text and a selection status.
 */
export function usePhotoActions({ order, view, albums, onOpen, onSimilar, resetOn }: Props) {
  const qc = useQueryClient();
  const [sel, setSel] = useState<Selection>(NO_SELECTION);
  const [menu, setMenu] = useState<Menu | null>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [toast, setToast] = useState<ToastData | null>(null);
  const [touchFirst] = useState(() => typeof matchMedia !== "undefined" && matchMedia(TOUCH_FIRST).matches);
  const seq = useRef(0);
  const purge = useRef<Op | null>(null);
  const latest = useRef({ order, view, sel, albums, menu });
  latest.current = { order, view, sel, albums, menu };

  useEffect(() => { setSel(NO_SELECTION); setMenu(null); }, resetOn);  // deps: the caller's list

  // Escape ends a selection (the menu and cards stop the key first when they're open).
  useEffect(() => {
    if (!sel.ids.size) return;
    const key = (e: KeyboardEvent) => { if (e.key === "Escape" && !e.defaultPrevented) setSel(NO_SELECTION); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [sel.ids.size]);

  // A drag whose tile scrolled away (and so never got dragend) still ends: pointer events resume after any drag.
  useEffect(() => {
    if (!drag) return;
    const end = () => setDrag(null);
    window.addEventListener("pointermove", end);
    window.addEventListener("drop", end);
    return () => { window.removeEventListener("pointermove", end); window.removeEventListener("drop", end); };
  }, [drag]);

  const say = useCallback((t: Omit<ToastData, "id">) => setToast({ ...t, id: ++seq.current }), []);
  const dismiss = useCallback(() => setToast(null), []);

  /** Run a change, refresh what the sidebar and wall show, and say so (with Undo). Returns the error, if any. */
  const run = useCallback(async (op: Op, o: { undoable?: boolean; quiet?: boolean } = {}): Promise<string | null> => {
    try {
      const done = await perform(op, api);
      qc.setQueryData<Album[]>(["albums"], (list) => albumsAfter(list, op, done));  // the sidebar now; the refetch confirms
      if (takesPhotosAway(op, latest.current.view)) setSel(NO_SELECTION);
      const undo = o.undoable === false ? undefined : done.undo;
      say({ text: done.text, undo: undo && (() => { setToast(null); void run(undo, { undoable: false }); }) });
      return null;
    } catch (e) {
      const msg = (e as Error).message || "something went wrong";
      if (!o.quiet) say({ text: failText(op, msg), error: true });
      return msg;
    } finally {
      for (const queryKey of LIBRARY_KEYS) void qc.invalidateQueries({ queryKey });
    }
  }, [qc, say]);

  const closeMenu = useCallback((refocus: boolean) => {
    const m = latest.current.menu;
    setMenu(null);
    if (refocus && m?.tile.isConnected) m.tile.focus({ preventScroll: true });
  }, []);

  const dragging = useMemo(() => new Set(drag?.ids ?? []), [drag]);
  const tile: TileActions = useMemo(() => ({
    selected: sel.ids,
    dragging,
    draggable: !touchFirst && view.kind !== "trash",
    select: (id, e) => {
      const { order, sel } = latest.current;
      const next = clickSelection(sel, id, { toggle: e.metaKey || e.ctrlKey, range: e.shiftKey }, order);
      if (next) { setSel(next); return true; }
      if (sel.ids.size) setSel(NO_SELECTION);  // a plain click opens the photo and ends the selection
      return false;
    },
    menu: (id, at, el) => {
      const { order, sel, view } = latest.current;
      if (sel.ids.size && !sel.ids.has(id)) setSel(NO_SELECTION);  // a photo outside the selection: the menu is for it alone
      const r = el.getBoundingClientRect();
      setMenu({ key: ++seq.current, id, ids: targetIds(id, sel.ids, order), view, tile: el, keyboard: !at,
        at: at ?? { x: r.left + r.width / 2, y: r.top + r.height / 2 } });
    },
    dragStart: (id, e, img) => {
      const { order, sel, view } = latest.current;
      const ids = targetIds(id, sel.ids, order).slice(0, MAX_DRAG);
      e.dataTransfer.setData(PHOTO_DRAG, encodeDrag(ids));
      e.dataTransfer.effectAllowed = "copyMove";
      const ghost = dragGhost(img, ids.length);
      document.body.append(ghost);
      e.dataTransfer.setDragImage(ghost, ghost.offsetWidth / 2, ghost.offsetHeight / 2);
      setTimeout(() => ghost.remove(), 0);
      setMenu(null);
      requestAnimationFrame(() => setDrag({ ids, from: view }));  // not during dragstart: changing the source can cancel it
    },
    dragEnd: () => setDrag(null),
  }), [sel.ids, dragging, touchFirst, view.kind]);

  const drop: SidebarDrop = useMemo(() => ({
    active: !!drag,
    can: (t) => canDrop(t, drag),
    onDrop: (t, ids) => {
      setDrag(null);
      const op = dropOp(t, ids, latest.current.albums);
      if (op) void run(op);
    },
  }), [drag, run]);

  const pick = (item: MenuItem) => {
    const m = latest.current.menu;
    if (!m) return;
    closeMenu(m.keyboard);
    const v = m.view;
    if (item.id === "open") onOpen(m.id, m.tile.getBoundingClientRect());
    else if (item.id === "similar" || item.id === "place") onSimilar(m.id, item.id === "place");
    else if (item.id === "add" && item.album) void run({ kind: "add", album: item.album, ids: m.ids });
    else if (item.id === "remove" && v.kind === "album") {
      void run({ kind: "remove", album: { id: v.id, name: albums?.find((a) => a.id === v.id)?.name ?? "this album" }, ids: m.ids });
    } else if (item.id === "trash") void run({ kind: "trash", ids: m.ids });
    else if (item.id === "restore") void run({ kind: "restore", ids: m.ids });
  };

  const menuNode = menu && (
    <PhotoMenu key={menu.key} at={menu.at} entries={menuEntries(menu.view, menu.ids.length, albums)} count={menu.ids.length}
      keyboard={menu.keyboard} onPick={pick} onClose={closeMenu}
      onNewAlbum={async (name) => {
        const err = await run({ kind: "create", name, ids: menu.ids }, { quiet: true });
        if (!err) closeMenu(menu.keyboard);
        return err;
      }}
      onPurgePlan={async () => {
        const p = await purgePlan(menu.ids, api);
        purge.current = p.op;
        return p.n;
      }}
      onPurge={() => {
        const op = purge.current;
        purge.current = null;
        closeMenu(menu.keyboard);
        if (op) void run(op, { undoable: false });
      }} />
  );

  const clear = () => setSel(NO_SELECTION);
  const selectionStatus: ReactNode = sel.ids.size ? (
    <>
      <span>{photosLabel(sel.ids.size)} selected</span>
      <button onClick={clear} className="rounded-full px-1.5 font-medium underline-offset-2 hover:underline">Clear</button>
    </>
  ) : null;

  return {
    tile,
    drop,
    menu: menuNode,
    toast: toast && <Toast key={toast.id} toast={toast} onDone={dismiss} />,
    live: toast?.text ?? (sel.ids.size ? `${photosLabel(sel.ids.size)} selected` : ""),
    selectionStatus,
  };
}
