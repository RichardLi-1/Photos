import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { isCommand } from "./agent";
import { api, queryKey, type AgentAlbum, type AgentReply, type Album, type MatchContext, type Query } from "./api";
import { isQuestion } from "./ask";
import { AgentCard } from "./components/AgentCard";
import { AskCard } from "./components/AskCard";
import { Edges } from "./components/Edges";
import { MacDownload } from "./components/MacDownload";
import { MatchCard } from "./components/MatchCard";
import { usePhotoActions } from "./components/PhotoActions";
import { SearchBar } from "./components/SearchBar";
import { Sidebar, SidebarToggle } from "./components/Sidebar";
import { TestBadge } from "./components/TestBadge";
import { TileActionsContext } from "./components/Tile";
import { Wall } from "./components/Wall";
import { emptyMessage, parsedChips } from "./parsed";
import { isPhotoDrag } from "./photoActions";
import { albumAfter, changedLibrary, initialOpen, isOpen, LIBRARY, LIBRARY_KEYS, nextOffset, openReducer, sandboxNote, upsertAlbum, viewStatus, wallInset, WIDE_QUERY, type View } from "./sidebar";
import { startVisits } from "./visits";
import { CASE_STUDY } from "./writeups";

const PAGE = 400;
const STRIPES = new URLSearchParams(location.search).has("stripes");  // debug: high-contrast backdrop for the glass
const SIDEBAR_ID = "sidebar";
const DOCKED_KEY = "photos.sidebar.docked";  // "0" = the person hid the docked sidebar (a per-browser preference)

type Ask = { question: string; file: File | null };
type Agent = { data: AgentReply | null; busy: boolean; error: string | null; album?: { id: number; ids: number[] } | null };

export default function App() {
  const [query, setQuery] = useState<Query | null>(() => {
    const q = new URLSearchParams(location.search).get("q");
    return q ? { kind: "text", q } : null;
  });
  const [ask, setAsk] = useState<Ask | null>(null);
  const [text, setText] = useState(query?.kind === "text" ? query.q : "");
  const [image, setImage] = useState<File | null>(null);
  const [picked, setPicked] = useState<{ id: number; rect: DOMRect } | null>(null);
  const [agent, setAgent] = useState<Agent | null>(null);
  const [agentMode, setAgentMode] = useState(false);
  const [view, setView] = useState<View>(LIBRARY);  // the wall under any search: Library, an album, Recently deleted
  const session = useRef<string | undefined>(undefined);
  const qc = useQueryClient();
  const closeCard = useCallback(() => setPicked(null), []);
  const reset = useCallback(() => { setText(""); setImage(null); setQuery(null); setAsk(null); setAgent(null); }, []);

  // Sidebar: docked beside the wall on wide screens (unless hidden), a drawer over a dim backdrop on narrow ones.
  const wide = useMedia(WIDE_QUERY);
  const [side, sideDo] = useReducer(openReducer, undefined, () => initialOpen(readPref(DOCKED_KEY) !== "0"));
  useEffect(() => writePref(DOCKED_KEY, side.docked ? null : "0"), [side.docked]);
  useEffect(() => { if (wide) sideDo({ type: "close" }); }, [wide]);  // a drawer left open doesn't reappear after a resize
  const sideOpen = isOpen(side, wide), drawer = !wide && sideOpen, inset = wallInset(side, wide);
  const toggle = useRef<HTMLButtonElement>(null);
  const closeDrawer = useCallback(() => { sideDo({ type: "close" }); toggle.current?.focus({ preventScroll: true }); }, []);
  const select = useCallback((v: View) => {
    reset();
    setView(v);
    window.scrollTo({ top: 0 });
    if (!wide) { sideDo({ type: "picked", wide }); toggle.current?.focus({ preventScroll: true }); }
  }, [reset, wide]);

  // The agent: one request at a time; every reply replaces the card. Mutations make cached searches stale (trash hides photos).
  const agentCall = useCallback(async (run: (sid: string | undefined) => Promise<AgentReply>, mutates = false) => {
    setAgent((a) => ({ data: a?.data ?? null, busy: true, error: null, album: a?.album }));
    try {
      const data = await run(session.current);
      session.current = data.session_id;
      setAgent({ data, busy: false, error: null });
      // A new or grown album reaches the sidebar with the reply; the refetch below only confirms it.
      const made = albumAfter(data);
      if (made) qc.setQueryData<Album[]>(["albums"], (list) => upsertAlbum(list, made));
      if (changedLibrary(data, mutates)) for (const queryKey of LIBRARY_KEYS) qc.invalidateQueries({ queryKey });
    } catch (e) {
      setAgent({ data: null, busy: false, error: (e as Error).message });
    }
  }, [qc]);
  const sendAgent = useCallback((t: string) => {
    setQuery(null); setAsk(null);
    agentCall((sid) => api.agent.message(t, sid));
  }, [agentCall]);
  const pendingId = agent?.data?.pending?.id, undoId = agent?.data?.undo?.id;
  const agentConfirm = useCallback(() => pendingId && agentCall((sid) => api.agent.confirm(sid!, pendingId), true), [agentCall, pendingId]);
  const agentCancel = useCallback(() => pendingId && agentCall((sid) => api.agent.cancel(sid!, pendingId)), [agentCall, pendingId]);
  const agentUndo = useCallback(() => undoId && agentCall((sid) => api.agent.undo(sid!, undoId), true), [agentCall, undoId]);
  const openAlbum = useCallback(async (a: AgentAlbum) => {
    try {
      const page = await api.album(a.id);
      setAgent((s) => s && { ...s, album: { id: a.id, ids: page.photos.map((p) => p.id) } });
      window.scrollTo({ top: 0 });
    } catch (e) {
      setAgent((s) => s && { ...s, error: (e as Error).message });
    }
  }, []);

  const stats = useQuery({ queryKey: ["stats"], queryFn: api.stats, staleTime: 60_000 });
  // Visitor tracking runs only on the hosted demo (its /api/stats has `demo`); the local app never sends anything.
  useEffect(() => { if (stats.data?.demo) startVisits(); }, [stats.data]);
  const browse = useInfiniteQuery({
    queryKey: ["browse"],
    queryFn: ({ pageParam }) => api.browse(pageParam, PAGE),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => (pages.length * PAGE < last.total ? pages.length * PAGE : undefined),
    staleTime: Infinity,
  });
  // Sidebar data (same-origin, so the demo's per-visitor cookie rides along). Agent changes invalidate these (LIBRARY_KEYS).
  const albums = useQuery({ queryKey: ["albums"], queryFn: api.albums, staleTime: 60_000, retry: 1 });
  const trashTotal = useQuery({ queryKey: ["trash", "total"], queryFn: () => api.trash(0, 1), select: (r) => r.total, staleTime: 60_000, retry: false });
  const albumId = view.kind === "album" ? view.id : null;
  const album = useInfiniteQuery({
    queryKey: ["album", albumId],
    queryFn: ({ pageParam }) => api.album(albumId!, pageParam),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => nextOffset(pages.map((p) => p.photos.length), last.album.count),
    enabled: albumId !== null,
    retry: false,
  });
  const trash = useInfiniteQuery({
    queryKey: ["trash", "list"],
    queryFn: ({ pageParam }) => api.trash(pageParam),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => nextOffset(pages.map((p) => p.photos.length), last.total),
    enabled: view.kind === "trash",
    retry: false,
  });
  // An album the agent just deleted (or renamed away in another tab) drops the wall back to the library.
  useEffect(() => {
    if (view.kind === "album" && albums.data && !albums.data.some((a) => a.id === view.id)) setView(LIBRARY);
  }, [albums.data, view]);
  const search = useQuery({
    queryKey: ["search", ...(query ? queryKey(query) : [])],
    queryFn: async () => {
      const t = performance.now();
      const r = await api.search(query!);
      return { ...r, ms: performance.now() - t };
    },
    enabled: !!query,
    staleTime: Infinity,
    retry: false,
  });
  const asked = useQuery({
    queryKey: ["ask", ask?.question, ...(ask?.file ? [ask.file.name, ask.file.size, ask.file.lastModified] : [])],
    queryFn: async ({ signal }) => {
      const t = performance.now();
      const r = await api.ask(ask!.question, ask!.file, signal);
      return { ...r, ms: performance.now() - t };
    },
    enabled: !!ask,
    staleTime: Infinity,
    retry: false,
  });

  // Drop a photo anywhere to search by it. (Not tiles dragged from the wall: they only drop on the sidebar.)
  useEffect(() => {
    const over = (e: DragEvent) => { if (!isPhotoDrag(e.dataTransfer?.types)) e.preventDefault(); };
    const drop = (e: DragEvent) => {
      if (isPhotoDrag(e.dataTransfer?.types)) return;
      e.preventDefault();
      const f = [...(e.dataTransfer?.files ?? [])].find((f) => f.type.startsWith("image/"));
      if (f) { setImage(f); setAsk(null); setQuery({ kind: "image", file: f, text: "" }); }
    };
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => { window.removeEventListener("dragover", over); window.removeEventListener("drop", drop); };
  }, []);

  useEffect(() => {
    setPicked(null);
    window.scrollTo({ top: 0 });
    history.replaceState(null, "", query?.kind === "text" ? `?q=${encodeURIComponent(query.q)}` : location.pathname + keepFlags());
  }, [query, ask, agent?.data, view]);

  const answer = ask ? asked.data : undefined;
  const verified = useMemo(() => new Set(answer?.results.filter((r) => r.verified).map((r) => r.id)), [answer]);

  const ctx: MatchContext = answer ? { q: answer.plan.queries[0] }
    : query?.kind === "text" ? { q: query.q }
    : query?.kind === "similar" ? { ref: query.id }
    : query?.kind === "image" ? { tags: search.data?.qtags }
    : {};

  // While the agent card is open the wall shows what it's about: an opened album, the photos a pending action
  // affects, or the reply's results. While a request runs (or for replies without photos) the wall stays put.
  const agentIds = agent?.album?.ids ?? agent?.data?.pending?.photo_ids ?? agent?.data?.results?.photo_ids;
  const [lastAgentIds, setLastAgentIds] = useState<number[] | undefined>(undefined);
  useEffect(() => { if (!agent) setLastAgentIds(undefined); else if (agentIds?.length) setLastAgentIds(agentIds); }, [agent, agentIds]);
  const shownAgentIds = agent ? (agentIds?.length ? agentIds : lastAgentIds) : undefined;

  // Under any search, answer or agent reply: the sidebar's view (the library, an album, Recently deleted).
  const viewIds = view.kind === "album" ? (album.data?.pages.flatMap((p) => p.photos.map((x) => x.id)) ?? [])
    : view.kind === "trash" ? (trash.data?.pages.flatMap((p) => p.photos.map((x) => x.id)) ?? [])
    : (browse.data?.pages.flatMap((p) => p.ids) ?? []);
  const more = view.kind === "album" ? album : view.kind === "trash" ? trash : browse;
  const onEnd = () => more.hasNextPage && !more.isFetchingNextPage && more.fetchNextPage();
  const trashCount = trash.data?.pages[0]?.total ?? trashTotal.data;
  const viewText = viewStatus(view.kind === "album"
    ? { kind: "album", name: album.data?.pages[0]?.album.name ?? albums.data?.find((a) => a.id === view.id)?.name,
        total: album.data?.pages[0]?.album.count, loading: album.isPending, error: album.error?.message }
    : view.kind === "trash" ? { kind: "trash", total: trash.data?.pages[0]?.total, loading: trash.isPending, error: trash.error?.message }
    : { kind: "library" });
  const covered = !!(query || ask || agent);  // a search, answer or agent reply is on the wall: no sidebar item is current
  const note = sandboxNote(stats.data?.demo);

  // While an answer is pending the current wall stays put; then it shows the answer's results, verified first.
  const ids = shownAgentIds ?? (answer ? answer.results.map((r) => r.id)
    : query ? (search.data?.results.map((r) => r.id) ?? [])
    : viewIds);
  const browsing = !query && !answer && !shownAgentIds;
  // Selection, the photo menu, drag and drop onto the sidebar, and the toast with Undo (components/PhotoActions.tsx).
  const actions = usePhotoActions({ order: ids, view: covered ? LIBRARY : view, albums: albums.data,
    onOpen: (id, rect) => setPicked({ id, rect }),
    onSimilar: (id, place) => { setPicked(null); setImage(null); setAsk(null); setAgent(null); setQuery({ kind: "similar", id, place }); },
    resetOn: [query, ask, agent?.data, view] });
  const n = stats.data?.photos;
  const chips = parsedChips(search.data?.parsed);
  const status = agent || ask ? null
    : !query ? viewText
    : search.isFetching ? "Searching…"
    : search.error ? `Search failed: ${(search.error as Error).message}`
    : search.data && !search.data.results.length ? emptyMessage(search.data.parsed, stats.data?.date_range)
    : search.data ? <>{chips.map((c) => <Chip key={c}>{c}</Chip>)}<span>{search.data.results.length} best matches · {Math.round(search.data.ms)} ms · on-device</span></>
    : null;

  return (
    <main className="min-h-dvh">
      {/* Everything but the sidebar and its button goes inert while the drawer is open (focus and screen readers stay in it). */}
      <div inert={drawer}>
      {STRIPES && <div className="fixed inset-0 bg-[repeating-linear-gradient(90deg,#111_0_24px,#fff_24px_48px),repeating-linear-gradient(0deg,transparent_0_46px,#e33_46px_48px)]" />}
      {!STRIPES && <TileActionsContext value={actions.tile}><Wall ids={ids} onEnd={browsing ? onEnd : undefined} inset={inset}
        verified={answer && !shownAgentIds ? verified : undefined} story={browsing && view.kind === "library" && !ask && !agent ? { photos: n, hero: stats.data?.demo?.hero } : null}
        onPick={(id, rect) => setPicked({ id, rect })} /></TileActionsContext>}
      <Edges left={!(wide && sideOpen)} />{/* no frosted left strip beside the docked sidebar */}
      {picked && (
        <MatchCard key={picked.id} id={picked.id} anchor={picked.rect} ctx={ctx} onClose={closeCard}
          onMore={(id, place) => { setPicked(null); setImage(null); setAsk(null); setQuery({ kind: "similar", id, place }); }} />
      )}
      <SearchBar
        text={text}
        onText={setText}
        placeholder={n ? `Try it on ${n.toLocaleString()} public images` : "Search photos"}
        status={actions.selectionStatus ?? status}
        image={image}
        onSearch={(t) => {
          if (t && (agentMode || isCommand(t))) sendAgent(t);
          else if (isQuestion(t)) { setAgent(null); setQuery(null); setAsk({ question: t, file: image }); }
          else { setAgent(null); setAsk(null); setQuery(image ? { kind: "image", file: image, text: t } : { kind: "text", q: t }); }
        }}
        onImage={(f) => { setImage(f); if (f) { setAgent(null); setAsk(null); setQuery({ kind: "image", file: f, text: "" }); } }}
        onClear={reset}
        agentMode={agentMode}
        onAgentMode={setAgentMode}
        inset={inset}
      >
        {agent && (
          <AgentCard data={agent.data} busy={agent.busy} error={agent.error} albumId={agent.album?.id}
            onConfirm={agentConfirm} onCancel={agentCancel} onUndo={agentUndo} onSend={sendAgent} onAlbum={openAlbum}
            onClose={reset} note={wide && sideOpen ? null : note /* one note on screen: the docked sidebar already shows it */} />
        )}
        {ask && (
          <AskCard key={ask.question} data={asked.data} error={asked.error} pending={asked.isFetching}
            hasImage={!!ask.file} onRetry={() => asked.refetch()} onClose={reset} />
        )}
        {actions.toast}
      </SearchBar>
      <MacDownload />{/* top-right, opposite the sidebar button; under the drawer's backdrop and the match card */}
      </div>
      <p className="sr-only" aria-live="polite">{covered ? "" : viewText}</p>{/* outside the inert part: picking in the drawer announces */}
      <p className="sr-only" aria-live="polite">{actions.live}</p>
      {actions.menu}

      <Sidebar id={SIDEBAR_ID} open={sideOpen} modal={!wide} current={covered ? null : view} onSelect={select} onClose={closeDrawer}
        libraryCount={browse.data?.pages[0]?.total}
        albums={{ list: albums.data, loading: albums.isPending, error: albums.error?.message ?? null, retry: () => void albums.refetch() }}
        trashCount={trashCount} note={note} readHref={`?read=${CASE_STUDY}`} drop={actions.drop} />
      {/* top-left, like the sidebar button beside a Mac window's traffic lights: same place whether the sidebar is open or not */}
      <div className="fixed top-[calc(max(12px,env(safe-area-inset-top))+10px)] left-[calc(max(12px,env(safe-area-inset-left))+10px)] z-50 flex items-center gap-2">
        <SidebarToggle ref={toggle} open={sideOpen} controls={SIDEBAR_ID} onClick={() => sideDo({ type: "toggle", wide })} />
        <TestBadge inline />
      </div>
    </main>
  );
}

function Chip({ children }: { children: string }) {
  return <span className="rounded-full bg-white/20 px-2 py-px">{children}</span>;
}

/** Live match for a media query (the sidebar's docked/drawer breakpoint). */
function useMedia(q: string) {
  const [on, setOn] = useState(() => typeof matchMedia !== "undefined" && matchMedia(q).matches);
  useEffect(() => {
    const m = matchMedia(q), change = () => setOn(m.matches);
    change();
    m.addEventListener("change", change);
    return () => m.removeEventListener("change", change);
  }, [q]);
  return on;
}

/** Per-browser UI preferences; storage can be missing or throw (private windows, blocked site data). */
function readPref(k: string) {
  try { return localStorage.getItem(k); } catch { return null; }
}
function writePref(k: string, v: string | null) {
  try { if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* not kept: fine */ }
}

/** Debug flags (?stripes, ?noglass) survive the URL rewrite. */
function keepFlags() {
  const p = new URLSearchParams(location.search), keep = new URLSearchParams();
  for (const k of ["stripes", "noglass"]) if (p.has(k)) keep.set(k, "");
  const s = keep.toString().replace(/=(&|$)/g, "$1");
  return s ? `?${s}` : "";
}
