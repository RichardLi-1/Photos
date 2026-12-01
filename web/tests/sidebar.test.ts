// The sidebar's pure logic (src/sidebar.ts) and its API calls (src/api.ts albums / album / trash).
import assert from "node:assert/strict";
import { test } from "node:test";

import { api, type AgentReply } from "../src/api.ts";
import {
  albumAfter, albumsAfter, changedLibrary, initialOpen, isOpen, LIBRARY_KEYS, nextIndex, nextOffset, openReducer, photosLabel, sameView,
  sandboxNote, SIDEBAR_MARGIN, SIDEBAR_WIDTH, upsertAlbum, viewStatus, wallInset, type Open, type OpenAction,
} from "../src/sidebar.ts";

test("sameView: kind, and the id for albums", () => {
  assert.ok(sameView({ kind: "library" }, { kind: "library" }));
  assert.ok(sameView({ kind: "album", id: 3 }, { kind: "album", id: 3 }));
  assert.ok(!sameView({ kind: "album", id: 3 }, { kind: "album", id: 4 }));
  assert.ok(!sameView({ kind: "trash" }, { kind: "library" }));
  assert.ok(!sameView(null, { kind: "library" }), "nothing is current while a search covers the wall");
});

const run = (s: Open, ...as: OpenAction[]) => as.reduce(openReducer, s);

test("sidebar opens docked on wide screens and closed (as a drawer) on narrow ones", () => {
  const s = initialOpen();
  assert.equal(isOpen(s, true), true);
  assert.equal(isOpen(s, false), false);
  assert.equal(isOpen(initialOpen(false), true), false, "a hidden preference is kept");
});

test("toggle flips only the current mode's state", () => {
  const s = initialOpen();
  const wide = run(s, { type: "toggle", wide: true });
  assert.deepEqual(wide, { docked: false, drawer: false });
  const narrow = run(s, { type: "toggle", wide: false });
  assert.deepEqual(narrow, { docked: true, drawer: true });
  assert.equal(isOpen(run(s, { type: "toggle", wide: true }, { type: "toggle", wide: true }), true), true);
});

test("drawer: Escape/backdrop and picking an item close it; the docked panel never auto-closes", () => {
  const open = run(initialOpen(), { type: "toggle", wide: false });
  assert.equal(isOpen(open, false), true);
  assert.equal(isOpen(run(open, { type: "close" }), false), false);
  assert.equal(isOpen(run(open, { type: "picked", wide: false }), false), false);
  const docked = initialOpen();
  assert.equal(run(docked, { type: "close" }), docked, "Escape doesn't hide the docked sidebar (same object: no re-render)");
  assert.equal(run(docked, { type: "picked", wide: true }), docked);
  assert.equal(isOpen(run(open, { type: "close" }), true), true, "closing the drawer keeps the docked preference");
});

test("wallInset: the docked panel plus a margin either side; nothing for a drawer or a hidden panel", () => {
  assert.equal(wallInset(initialOpen(), true), SIDEBAR_WIDTH + 2 * SIDEBAR_MARGIN);
  assert.equal(wallInset(initialOpen(false), true), 0);
  assert.equal(wallInset(run(initialOpen(), { type: "toggle", wide: false }), false), 0, "the drawer floats over the wall");
});

test("nextIndex: arrows wrap, Home/End jump, other keys are left alone", () => {
  assert.equal(nextIndex(0, 4, "ArrowDown"), 1);
  assert.equal(nextIndex(3, 4, "ArrowDown"), 0);
  assert.equal(nextIndex(0, 4, "ArrowUp"), 3);
  assert.equal(nextIndex(-1, 4, "ArrowDown"), 0, "from outside the list (e.g. Try again) to the first item");
  assert.equal(nextIndex(-1, 4, "ArrowUp"), 3);
  assert.equal(nextIndex(2, 4, "Home"), 0);
  assert.equal(nextIndex(2, 4, "End"), 3);
  assert.equal(nextIndex(2, 4, "Enter"), null);
  assert.equal(nextIndex(0, 0, "ArrowDown"), null);
});

test("nextOffset: pages until the total, and stops on an empty page", () => {
  assert.equal(nextOffset([200], 450), 200);
  assert.equal(nextOffset([200, 200], 450), 400);
  assert.equal(nextOffset([200, 200, 50], 450), undefined);
  assert.equal(nextOffset([12], 12), undefined);
  assert.equal(nextOffset([200, 0], 450), undefined, "a page that adds nothing (rows trashed meanwhile) ends it");
});

const reply = (steps: AgentReply["steps"], extra: Partial<AgentReply> = {}): AgentReply => ({ session_id: "s", reply: "", steps, ...extra });

test("changedLibrary: confirm/undo, an undo offer, or a finished mutating step", () => {
  assert.ok(changedLibrary(reply([]), true));
  assert.ok(changedLibrary(reply([], { undo: { id: "u", label: "Undo" } }), false));
  assert.ok(changedLibrary(reply([{ tool: "restore_photos", description: "", status: "done" }]), false), "a typed “undo” restores");
  assert.ok(changedLibrary(reply([{ tool: "create_album", description: "", status: "partial" }]), false));
  assert.ok(!changedLibrary(reply([{ tool: "trash_photos", description: "", status: "pending" }]), false), "still waiting for Confirm");
  assert.ok(!changedLibrary(reply([{ tool: "list_albums", description: "", status: "done" }]), false));
  const keys = LIBRARY_KEYS.map((k) => k[0]);
  for (const k of ["search", "browse", "albums", "album", "trash"]) assert.ok(keys.includes(k), k);
});

const step = (tool: string, status: AgentReply["steps"][number]["status"] = "done") => ({ tool, description: "", status });
const trees = { id: 3, name: "Trees", count: 30 };

test("albumAfter: an album read back after the reply's change, not one read before it", () => {
  const made = reply([step("list_albums"), step("search_photos"), step("create_album"), step("get_album")],
    { results: { photo_ids: [1], view: "album", album: trees } });
  assert.deepEqual(albumAfter(made), trees, "make an album: get_album runs after create_album");
  assert.deepEqual(albumAfter(reply([step("get_album"), step("rename_album")], { results: { photo_ids: [], view: "album", album: trees } })),
    null, "read, then renamed: the read is old");
  assert.deepEqual(albumAfter(reply([step("get_album"), step("delete_album", "pending")], { results: { photo_ids: [], view: "album", album: trees } })),
    trees, "a pending delete hasn't changed it");
  assert.equal(albumAfter(reply([step("create_album")], { results: { photo_ids: [], view: "photos" } })), null);
  assert.equal(albumAfter(reply([step("create_album", "failed")])), null);
});

const list = [{ id: 1, name: "beach", count: 4, cover: 9 }, { id: 2, name: "Zoo", count: 2, cover: null }];

test("upsertAlbum: a new album goes where list_albums puts it (NOCASE name, then id); others keep their order", () => {
  assert.deepEqual(upsertAlbum(list, trees)?.map((a) => a.name), ["beach", "Trees", "Zoo"]);
  assert.deepEqual(upsertAlbum(list, { id: 9, name: "Apples", count: 1 })?.map((a) => a.id), [9, 1, 2]);
  assert.deepEqual(upsertAlbum(list, { id: 1, name: "beach", count: 7 })?.[0], { id: 1, name: "beach", count: 7, cover: 9 }, "keeps the cover");
  assert.equal(upsertAlbum(list, trees)?.find((a) => a.id === 3)?.cover, null);
  assert.equal(upsertAlbum(undefined, trees), undefined, "not loaded yet: left to the fetch");
  assert.equal(list.length, 2, "never changes the cached array");
});

test("albumsAfter: the sidebar change a menu action or a drop makes", () => {
  const made = { n: 2, text: "", made: { id: 5, name: "Trip" } };
  assert.deepEqual(albumsAfter(list, { kind: "create", name: "Trip", ids: [1, 2] }, made)?.map((a) => [a.name, a.count]),
    [["beach", 4], ["Trip", 2], ["Zoo", 2]]);
  assert.equal(albumsAfter(list, { kind: "add", album: { id: 1, name: "beach" }, ids: [7, 8] }, { n: 2, text: "" })?.[0].count, 6);
  assert.equal(albumsAfter(list, { kind: "remove", album: { id: 2, name: "Zoo" }, ids: [7] }, { n: 1, text: "" })?.[1].count, 1);
  assert.deepEqual(albumsAfter(list, { kind: "delete-album", album: { id: 1, name: "beach" } }, { n: 1, text: "" })?.map((a) => a.id), [2]);
  assert.equal(albumsAfter(list, { kind: "add", album: { id: 99, name: "Gone" }, ids: [7] }, { n: 1, text: "" }), undefined);
  assert.equal(albumsAfter(list, { kind: "trash", ids: [7] }, { n: 1, text: "" }), undefined, "counts it can't see: the refetch");
});

test("viewStatus: the quiet line above the search bar", () => {
  assert.equal(viewStatus({ kind: "library" }), null);
  assert.equal(viewStatus({ kind: "album", name: "Kyoto", total: 48 }), "Kyoto · 48 photos");
  assert.equal(viewStatus({ kind: "album", name: "Kyoto", total: 1 }), "Kyoto · 1 photo");
  assert.equal(viewStatus({ kind: "album", name: "Kyoto", loading: true }), "Kyoto · loading…");
  assert.equal(viewStatus({ kind: "album", name: "Kyoto", total: 0 }), "Kyoto is empty");
  assert.equal(viewStatus({ kind: "album", total: 0 }), "This album is empty");
  assert.equal(viewStatus({ kind: "trash", total: 0 }), "Recently deleted is empty");
  assert.equal(viewStatus({ kind: "trash", total: 1200 }), "Recently deleted · 1,200 photos");
  assert.equal(viewStatus({ kind: "trash", error: "HTTP 404" }), "Couldn’t load Recently deleted: HTTP 404");
  assert.equal(photosLabel(0), "0 photos");
});

test("sandboxNote: only when the demo says agent changes go to a sandbox", () => {
  assert.equal(sandboxNote(undefined), null, "the local app");
  const demo = { ask: false, upload: false, credits: "/credits" };
  assert.equal(sandboxNote(demo), null, "today's demo: no agent_writes field");
  assert.equal(sandboxNote({ ...demo, agent_writes: false, sandbox_minutes: 30 }), null);
  assert.equal(sandboxNote({ ...demo, agent_writes: true, sandbox_minutes: 30 }),
    "Changes you make here are only visible to you and reset after 30 minutes.");
  assert.equal(sandboxNote({ ...demo, agent_writes: true }), "Changes you make here are only visible to you and reset after a while.");
  assert.equal(sandboxNote({ ...demo, agent_writes: true, sandbox_minutes: 1 }), "Changes you make here are only visible to you and reset after 1 minute.");
});

async function withFetch<T>(body: unknown, fn: (seen: string[]) => Promise<T>, status = 200): Promise<T> {
  const seen: string[] = [];
  const orig = globalThis.fetch;
  globalThis.fetch = (async (url: string) => {
    seen.push(String(url));
    return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  }) as typeof fetch;
  try { return await fn(seen); } finally { globalThis.fetch = orig; }
}

test("api.albums / album / trash: same-origin URLs, paging, response shapes", async () => {
  const albums = await withFetch({ ok: true, albums: [{ id: 3, name: "Kyoto", count: 48, cover: 9 }] }, async (seen) => {
    const r = await api.albums();
    assert.deepEqual(seen, ["/api/albums"]);
    return r;
  });
  assert.equal(albums[0].name, "Kyoto");

  await withFetch({ album: { id: 3, name: "Kyoto", count: 450 }, photos: [{ id: 1 }] }, async (seen) => {
    await api.album(3);
    await api.album(3, 200);
    assert.deepEqual(seen, ["/api/albums/3?limit=200", "/api/albums/3?limit=200&offset=200"]);
  });

  const t = await withFetch({ total: 2, photos: [{ id: 5, reason: "duplicate", days_in_trash: 1.5 }, { id: 6 }] }, async (seen) => {
    const r = await api.trash();
    await api.trash(0, 1);
    await api.trash(200);
    assert.deepEqual(seen, ["/api/trash?limit=200", "/api/trash?limit=1", "/api/trash?limit=200&offset=200"]);
    return r;
  });
  assert.deepEqual(t.photos.map((p) => p.id), [5, 6]);
  assert.equal(t.total, 2);
});

test("api: a 200 that isn't the expected JSON (an HTML fallback page) is an error, not an empty list", async () => {
  await withFetch("<!doctype html><title>Photos</title>", async () => {
    await assert.rejects(api.albums(), /unexpected response/);
    await assert.rejects(api.trash(), /unexpected response/);
    await assert.rejects(api.album(1), /unexpected response/);
  });
  await withFetch({ detail: "no album 9" }, async () => {
    await assert.rejects(api.album(9), (e: Error & { status?: number }) => e.message === "no album 9" && e.status === 404);
  }, 404);
});
