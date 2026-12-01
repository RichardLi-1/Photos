// The photo menu and drag and drop (src/photoActions.ts): menu items per view, drops, selection, placement, and the
// changes they run against the tools API (api.ts over a fake fetch), two-step confirms and undos included.
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  canDrop, chunks, clickSelection, decodeDrag, doneText, dropEffect, dropOp, encodeDrag, failText, isPhotoDrag, keepOnScreen, menuEntries,
  NO_SELECTION, perform as run, PHOTO_DRAG, placeMenu, placeSubmenu, purgePlan as plan, takesPhotosAway, targetIds, TRASH_REASON,
  type MenuEntry, type Op,
} from "../src/photoActions.ts";
import { api } from "../src/api.ts";

const perform = (op: Op) => run(op, api);
const purgePlan = (ids: number[]) => plan(ids, api);

const ALBUMS = [{ id: 1, name: "Beach" }, { id: 2, name: "Kyoto" }];

/** A menu as text: items by id (albums as add:<name>), "▸" for the submenu, "—" separators, "#" the header. */
function shape(es: MenuEntry[]): string[] {
  return es.map((e) => e.kind === "separator" ? "—" : e.kind === "header" ? `# ${e.label}`
    : e.kind === "submenu" ? `▸ ${e.label}: ${shape(e.items).join(", ")}`
    : e.id === "add" ? `add:${e.album?.name}` : e.id);
}

test("menu: one photo in the library", () => {
  assert.deepEqual(shape(menuEntries({ kind: "library" }, 1, ALBUMS)), [
    "open", "similar", "place", "—", "▸ Add to album: add:Beach, add:Kyoto, —, new-album", "—", "trash",
  ]);
  const labels = menuEntries({ kind: "library" }, 1, ALBUMS).flatMap((e) => (e.kind === "item" || e.kind === "submenu" ? [e.label] : []));
  assert.deepEqual(labels, ["Open", "More like this", "Same place", "Add to album", "Move to Recently deleted"]);  // sentence case
});

test("menu: an album offers to take photos out, and not to add them to itself", () => {
  assert.deepEqual(shape(menuEntries({ kind: "album", id: 2 }, 1, ALBUMS)), [
    "open", "similar", "place", "—", "▸ Add to album: add:Beach, —, new-album", "remove", "—", "trash",
  ]);
  const remove = menuEntries({ kind: "album", id: 2 }, 1, ALBUMS).find((e) => e.kind === "item" && e.id === "remove");
  assert.equal(remove?.kind === "item" && remove.label, "Remove from album");
});

test("menu: Recently deleted restores or deletes forever (red), nothing else changes", () => {
  const es = menuEntries({ kind: "trash" }, 1, ALBUMS);
  assert.deepEqual(shape(es), ["open", "similar", "place", "—", "restore", "purge"]);
  const purge = es.at(-1)!;
  assert.ok(purge.kind === "item" && purge.label === "Delete forever" && purge.destructive);
  assert.deepEqual(shape(menuEntries({ kind: "trash" }, 3)), ["# 3 photos", "restore", "purge"]);
});

test("menu: several photos get a count instead of Open / More like this; no albums yet still offers New album", () => {
  assert.deepEqual(shape(menuEntries({ kind: "library" }, 4)), ["# 4 photos", "▸ Add to album: new-album", "—", "trash"]);
  assert.deepEqual(shape(menuEntries({ kind: "album", id: 1 }, 2, [ALBUMS[0]])), ["# 2 photos", "▸ Add to album: new-album", "remove", "—", "trash"]);
});

test("placeMenu: at the point, flipped and clamped to stay on screen", () => {
  assert.deepEqual(placeMenu({ x: 100, y: 100 }, 220, 300, 1280, 800), { left: 100, top: 100 });
  assert.deepEqual(placeMenu({ x: 1200, y: 700 }, 220, 300, 1280, 800), { left: 980, top: 400 }, "flips left and up");
  assert.deepEqual(placeMenu({ x: 150, y: 400 }, 220, 600, 390, 640), { left: 150 - 0, top: 32 }, "too tall either way: clamped");
  const p = placeMenu({ x: 380, y: 10 }, 240, 200, 390, 844);
  assert.ok(p.left >= 8 && p.left + 240 <= 390 - 8 + 1e-9, "a phone: fits inside the 8 px margin");
  const q = placeMenu({ x: 200, y: 10 }, 240, 200, 390, 844);
  assert.ok(q.left >= 8 && q.left + 240 <= 382, `neither side fits: clamped (${q.left})`);
});

test("keepOnScreen: a panel that grew stays put, nudged only as far as it must", () => {
  assert.deepEqual(keepOnScreen({ left: 97, top: 491 }, 300, 425, 390, 844), { left: 82, top: 411 });
  assert.deepEqual(keepOnScreen({ left: 97, top: 100 }, 224, 200, 390, 844), { left: 97, top: 100 });
});

test("placeSubmenu: beside the panel, left if the right is out of room, null on a phone", () => {
  assert.deepEqual(placeSubmenu({ left: 100, right: 324 }, 200, 220, 160, 1280, 800), { left: 324, top: 200 });
  assert.deepEqual(placeSubmenu({ left: 900, right: 1124 }, 200, 220, 160, 1280, 800), { left: 680, top: 200 });
  assert.deepEqual(placeSubmenu({ left: 900, right: 1124 }, 760, 220, 160, 1280, 800), { left: 680, top: 632 }, "kept above the bottom");
  assert.equal(placeSubmenu({ left: 60, right: 300 }, 200, 220, 160, 390, 844), null);
});

test("selection: Cmd/Ctrl toggles, Shift selects a run in wall order, a plain click opens", () => {
  const order = [10, 11, 12, 13, 14];
  const a = clickSelection(NO_SELECTION, 11, { toggle: true, range: false }, order)!;
  assert.deepEqual([...a.ids], [11]);
  const b = clickSelection(a, 14, { toggle: false, range: true }, order)!;
  assert.deepEqual([...b.ids].sort(), [11, 12, 13, 14]);
  const c = clickSelection(b, 12, { toggle: true, range: false }, order)!;
  assert.deepEqual([...c.ids].sort(), [11, 13, 14], "toggled out");
  assert.equal(clickSelection(c, 10, { toggle: false, range: false }, order), null, "plain click: open, not select");
  const d = clickSelection(NO_SELECTION, 13, { toggle: false, range: true }, order)!;
  assert.deepEqual([...d.ids], [13], "Shift with no anchor yet selects just that one");
});

test("targetIds: the selection (in wall order) when the photo is in it, else just that photo", () => {
  const sel = new Set([14, 11, 99]);  // 99: selected, then scrolled out of what the wall holds
  assert.deepEqual(targetIds(11, sel, [10, 11, 12, 13, 14]), [11, 14, 99]);
  assert.deepEqual(targetIds(12, sel, [10, 11, 12, 13, 14]), [12]);
  assert.deepEqual(targetIds(5, new Set(), []), [5]);
});

test("drops: albums take photos from anywhere but themselves; Recently deleted from anywhere but itself", () => {
  const lib = { ids: [1, 2], from: { kind: "library" as const } };
  assert.ok(canDrop({ kind: "album", id: 3 }, lib));
  assert.ok(canDrop({ kind: "trash" }, lib));
  assert.ok(!canDrop({ kind: "album", id: 3 }, { ids: [1], from: { kind: "album", id: 3 } }), "already there");
  assert.ok(canDrop({ kind: "album", id: 4 }, { ids: [1], from: { kind: "album", id: 3 } }));
  assert.ok(canDrop({ kind: "trash" }, { ids: [1], from: { kind: "album", id: 3 } }));
  assert.ok(!canDrop({ kind: "album", id: 3 }, { ids: [1], from: { kind: "trash" } }), "restore first");
  assert.ok(!canDrop({ kind: "trash" }, { ids: [1], from: { kind: "trash" } }));
  assert.ok(!canDrop({ kind: "trash" }, null), "not our drag (a file, another tab)");
  assert.ok(!canDrop({ kind: "trash" }, { ids: [], from: { kind: "library" } }));
  assert.equal(dropEffect({ kind: "trash" }), "move");
  assert.equal(dropEffect({ kind: "album", id: 1 }), "copy");
});

test("dropOp: an album drop adds, a Recently deleted drop trashes; a vanished album does nothing", () => {
  assert.deepEqual(dropOp({ kind: "album", id: 2 }, [5, 6], ALBUMS), { kind: "add", album: { id: 2, name: "Kyoto" }, ids: [5, 6] });
  assert.deepEqual(dropOp({ kind: "trash" }, [5], ALBUMS), { kind: "trash", ids: [5] });
  assert.equal(dropOp({ kind: "album", id: 9 }, [5], ALBUMS), null);
});

test("drag data: our own type; only positive integer ids come back out", () => {
  assert.deepEqual(decodeDrag(encodeDrag([3, 1, 3])), [3, 1]);
  for (const bad of [null, "", "nope", "[]", "{}", "[1.5]", "[-1]", "[\"1\"]", "[0]", JSON.stringify(Array(1001).fill(1))]) {
    assert.equal(decodeDrag(bad), null, String(bad));
  }
  assert.ok(isPhotoDrag(["text/plain", PHOTO_DRAG]));
  assert.ok(!isPhotoDrag(["Files"]) && !isPhotoDrag(undefined) && !isPhotoDrag(null));
});

test("toast texts: sentence case, counts, album names", () => {
  const kyoto = { id: 2, name: "Kyoto" };
  assert.equal(doneText({ kind: "add", album: kyoto, ids: [1, 2] }, 2), "Added 2 photos to “Kyoto”");
  assert.equal(doneText({ kind: "add", album: kyoto, ids: [1] }, 0), "Already in “Kyoto”");
  assert.equal(doneText({ kind: "trash", ids: [1] }, 1), "Moved 1 photo to Recently deleted");
  assert.equal(doneText({ kind: "restore", ids: [1, 2, 3] }, 3), "Restored 3 photos");
  assert.equal(doneText({ kind: "remove", album: kyoto, ids: [1] }, 1), "Removed 1 photo from “Kyoto”");
  assert.equal(doneText({ kind: "create", name: "Trip", ids: [1] }, 1), "Made “Trip” with 1 photo");
  assert.equal(doneText({ kind: "purge", steps: [] }, 2), "Deleted 2 photos forever");
  assert.equal(failText({ kind: "trash", ids: [1] }, "too many requests"), "Couldn’t move to Recently deleted: too many requests");
  const lib = { kind: "library" } as const;
  assert.ok(takesPhotosAway({ kind: "trash", ids: [1] }, lib) && !takesPhotosAway({ kind: "add", album: kyoto, ids: [1] }, lib));
  assert.ok(takesPhotosAway({ kind: "remove", album: kyoto, ids: [1] }, { kind: "album", id: 2 }), "out of the album on the wall");
  assert.ok(!takesPhotosAway({ kind: "remove", album: kyoto, ids: [1] }, lib), "undoing an add made from the library");
});

// ---------------------------------------------------------------- photoOps against a fake tools API

type Call = { url: string; body: Record<string, unknown> };

/** fetch stand-in: records POST bodies; `reply(url, body)` answers (a number = that HTTP error). */
async function withApi<T>(reply: (url: string, body: Record<string, unknown>) => unknown, fn: (calls: Call[]) => Promise<T>): Promise<T> {
  const calls: Call[] = [];
  const orig = globalThis.fetch;
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    calls.push({ url: String(url), body });
    const r = reply(String(url), body);
    return typeof r === "number" ? new Response(JSON.stringify({ detail: `error ${r}` }), { status: r }) : new Response(JSON.stringify(r));
  }) as typeof fetch;
  try { return await fn(calls); } finally { globalThis.fetch = orig; }
}

test("trash: dry run, then the same call with its token; undo restores exactly what moved", async () => {
  const done = await withApi((url, b) => (b.dry_run ? { would_trash: 1, photo_ids: [7], confirm_token: "t1" } : { trashed: 1, photo_ids: [7] }),
    async (calls) => {
      const d = await perform({ kind: "trash", ids: [7, 8] });  // 8 was already in the trash
      assert.deepEqual(calls, [
        { url: "/api/trash", body: { photo_ids: [7, 8], reason: TRASH_REASON, dry_run: true } },
        { url: "/api/trash", body: { photo_ids: [7, 8], reason: TRASH_REASON, dry_run: false, confirm_token: "t1" } },
      ]);
      return d;
    });
  assert.equal(done.text, "Moved 1 photo to Recently deleted");
  assert.deepEqual(done.undo, { kind: "restore", ids: [7] });

  const back = await withApi(() => ({ restored: 1, photo_ids: [7] }), async (calls) => {
    const d = await perform(done.undo!);
    assert.deepEqual(calls, [{ url: "/api/trash/restore", body: { photo_ids: [7] } }]);
    return d;
  });
  assert.equal(back.text, "Restored 1 photo");
});

test("trash: nothing to do (no token) stops after the dry run", async () => {
  await withApi(() => ({ would_trash: 0, photo_ids: [], confirm_token: null }), async (calls) => {
    const d = await perform({ kind: "trash", ids: [7] });
    assert.equal(calls.length, 1);
    assert.equal(d.text, "Already in Recently deleted");
    assert.equal(d.undo, undefined);
  });
});

test("add: undo takes out only the photos this add put in (dry run + token for the removal)", async () => {
  const kyoto = { id: 2, name: "Kyoto" };
  const done = await withApi(() => ({ album: kyoto, added: 1, already_in_album: 1, added_ids: [5] }), (calls) => {
    const d = perform({ kind: "add", album: kyoto, ids: [4, 5] });
    return d.then((x) => { assert.deepEqual(calls, [{ url: "/api/albums/2/add", body: { photo_ids: [4, 5] } }]); return x; });
  });
  assert.equal(done.text, "Added 1 photo to “Kyoto”");
  assert.deepEqual(done.undo, { kind: "remove", album: kyoto, ids: [5] });

  await withApi((_, b) => (b.dry_run ? { album: kyoto, would_remove: 1, photo_ids: [5], confirm_token: "r1" } : { album: kyoto, removed: 1, photo_ids: [5] }),
    async (calls) => {
      const d = await perform(done.undo!);
      assert.deepEqual(calls.map((c) => c.body), [{ photo_ids: [5], dry_run: true }, { photo_ids: [5], dry_run: false, confirm_token: "r1" }]);
      assert.ok(calls.every((c) => c.url === "/api/albums/2/remove"));
      assert.equal(d.text, "Removed 1 photo from “Kyoto”");
      assert.deepEqual(d.undo, { kind: "add", album: kyoto, ids: [5] });
    });
});

test("add: an older server without added_ids still gets an undo when nothing was already there", async () => {
  const d = await withApi(() => ({ album: { id: 1, name: "A" }, added: 2, already_in_album: 0, skipped_trashed: [9] }),
    () => perform({ kind: "add", album: { id: 1, name: "A" }, ids: [3, 4, 9] }));
  assert.deepEqual(d.undo, { kind: "remove", album: { id: 1, name: "A" }, ids: [3, 4] });
});

test("new album: made with the photos; undo deletes the album (two steps)", async () => {
  const d = await withApi(() => ({ album: { id: 8, name: "Trip" }, added: 2 }), async (calls) => {
    const r = await perform({ kind: "create", name: "Trip", ids: [1, 2] });
    assert.deepEqual(calls, [{ url: "/api/albums", body: { name: "Trip", photo_ids: [1, 2] } }]);
    return r;
  });
  assert.equal(d.text, "Made “Trip” with 2 photos");
  assert.deepEqual(d.made, { id: 8, name: "Trip" }, "so the sidebar can list it before /api/albums is fetched again");
  assert.deepEqual(d.undo, { kind: "delete-album", album: { id: 8, name: "Trip" } });
  await withApi((_, b) => (b.dry_run ? { album: { id: 8, name: "Trip" }, confirm_token: "d1" } : { album: { id: 8, name: "Trip" }, deleted: true }),
    async (calls) => {
      await perform(d.undo!);
      assert.deepEqual(calls.map((c) => [c.url, c.body]), [["/api/albums/8/delete", { dry_run: true }],
        ["/api/albums/8/delete", { dry_run: false, confirm_token: "d1" }]]);
    });
});

test("delete forever: the dry run first (the person confirms in between), then exactly that call with its token", async () => {
  const plan = await withApi(() => ({ would_purge: 2, photo_ids: [3, 4], confirm_token: "p1" }), async (calls) => {
    const p = await purgePlan([3, 4]);
    assert.deepEqual(calls, [{ url: "/api/trash/purge", body: { photo_ids: [3, 4], dry_run: true } }]);
    return p;
  });
  assert.equal(plan.n, 2);
  const d = await withApi(() => ({ purged: 2, photo_ids: [3, 4] }), async (calls) => {
    const r = await perform(plan.op);
    assert.deepEqual(calls, [{ url: "/api/trash/purge", body: { photo_ids: [3, 4], dry_run: false, confirm_token: "p1" } }]);
    return r;
  });
  assert.equal(d.text, "Deleted 2 photos forever");
  assert.equal(d.undo, undefined, "can't be undone");
});

test("errors come back as the server's message; big selections go in the tools' batch sizes", async () => {
  await withApi(() => 409, async () => {
    await assert.rejects(perform({ kind: "create", name: "Trip", ids: [1] }), /error 409/);
  });
  const ids = Array.from({ length: 450 }, (_, i) => i + 1);
  await withApi((_, b) => ({ restored: (b.photo_ids as number[]).length, photo_ids: b.photo_ids }), async (calls) => {
    const d = await perform({ kind: "restore", ids });
    assert.deepEqual(calls.map((c) => (c.body.photo_ids as number[]).length), [200, 200, 50]);
    assert.equal(d.text, "Restored 450 photos");
  });
  assert.deepEqual(chunks([1, 2, 3], 2), [[1, 2], [3]]);
  assert.deepEqual(chunks([], 2), []);
});

test("every op kind has a toast and a failure text", () => {
  const ops: Op[] = [{ kind: "add", album: { id: 1, name: "A" }, ids: [1] }, { kind: "create", name: "N", ids: [] },
    { kind: "remove", album: { id: 1, name: "A" }, ids: [1] }, { kind: "delete-album", album: { id: 1, name: "A" } },
    { kind: "trash", ids: [1] }, { kind: "restore", ids: [1] }, { kind: "purge", steps: [] }];
  for (const op of ops) {
    assert.match(doneText(op, 1), /^[A-Z]/);
    assert.match(failText(op, "x"), /^Couldn’t .+: x$/);
  }
});
