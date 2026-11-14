// Hosted-demo visitor tracking (src/visits.ts): referral classification, what a card may contain, and (in a fake
// browser) which cards a page load sends.
import assert from "node:assert/strict";
import { mock, test } from "node:test";

import { classify, describeScroll, duration, leaveCard, pageLabel, scrubUrl, visitCard } from "../src/visits.ts";

const MAC = { url: "https://photos-demo.fly.dev/", referrer: "", platform: "MacIntel",
  ua: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15" };
const CASE_STUDY = "https://photos.richardli.dev/?read=photos-case-study";

test("classify: short params, then utm_source, then AI referrer, then stored", () => {
  assert.equal(classify("?l", "", "Email").source, "LinkedIn");
  assert.equal(classify("?g=1&utm_source=resume", "", null).source, "Resume");  // utm wins over a short param
  assert.equal(classify("?utm_source=richardli.dev&utm_campaign=photos&utm_content=chatgpt.com", "", null).source,
    "richardli.dev (originally chatgpt.com, via the photos page)");
  assert.equal(classify("?utm_source=chatgpt.com", "", null).source, "ChatGPT");
  const ref = classify("", "https://www.perplexity.ai/", "LinkedIn");
  assert.deepEqual([ref.source, ref.ai, ref.fresh], ["Perplexity", "Perplexity", true]);
  const back = classify("", "", "ChatGPT");  // a returning visitor keeps the source but isn't AI traffic forever
  assert.deepEqual([back.source, back.ai, back.fresh], ["ChatGPT", null, false]);
});

test("classify: ?m opts out; the app's own params are never a referral", () => {
  const l = classify("?m&q=beach+at+night&stripes", "", null);
  assert.equal(l.optOut, true);
  assert.equal(l.params.toString(), "");
  assert.equal(visitCard(l, MAC).webhookType, "regular_visit");
  const read = classify("?read=photos-case-study&len=short", "", null);  // the writeup page and its length slider
  assert.deepEqual([read.source, read.params.toString()], [null, ""]);
  assert.equal(visitCard(read, { ...MAC, url: CASE_STUDY }).webhookType, "regular_visit");
});

test("pageLabel: host + path + query, scrubbed, no scheme or hash", () => {
  assert.equal(pageLabel(CASE_STUDY), "photos.richardli.dev/?read=photos-case-study");
  assert.equal(pageLabel("https://photos-demo.fly.dev/"), "photos-demo.fly.dev/");
  assert.equal(pageLabel("https://photos.richardli.dev/?read=photos-case-study&len=short&q=my+secret#how"),
    "photos.richardli.dev/?read=photos-case-study&len=short");
  assert.equal(pageLabel("https://photos.richardli.dev/?q=my+secret"), "photos.richardli.dev/");
  assert.equal(pageLabel("http://localhost:5173/photo/42?w=384"), "localhost:5173/photo/:id?w=384");
});

test("duration and describeScroll", () => {
  assert.deepEqual([duration(400), duration(2600), duration(134_000), duration(3_780_000)], ["0s", "3s", "2m 14s", "1h 3m"]);
  assert.equal(describeScroll({ px: 0, pct: 0, viewportPx: 800 }), "no");
  assert.equal(describeScroll({ px: 120, pct: 2, viewportPx: 800 }), "a little (120 px)");
  assert.equal(describeScroll({ px: 300, pct: 100, viewportPx: 800 }), "100% of the page (300 px)");  // a short page
  assert.equal(describeScroll({ px: 4100, pct: 62, viewportPx: 800 }), "62% of the page (4,100 px)");
});

test("visitCard: routing and labels match Transit; titles name the URL", () => {
  assert.equal(visitCard(classify("", "", null), MAC).event, "👀 New visitor on photos-demo.fly.dev/");
  assert.equal(visitCard(classify("?read=photos-case-study", "", null), { ...MAC, url: CASE_STUDY }).event,
    "👀 New visitor on photos.richardli.dev/?read=photos-case-study");
  assert.equal(visitCard(classify("?l", "", null), MAC).webhookType, "referral_visit");
  const ai = visitCard(classify("?utm_source=chatgpt.com", "", null), MAC);
  assert.equal(ai.webhookType, "ai_referral_visit");
  assert.equal(ai.meta["🤖 AI assistant"], "ChatGPT (no referrer — often the mobile app)");
  const custom = visitCard(classify("?promo=spring", "", null), { ...MAC, url: "https://photos-demo.fly.dev/?promo=spring" });
  assert.equal(custom.event, "👀 New visitor — CUSTOM REFERRAL from **SPRING** on photos-demo.fly.dev/?promo=spring");
  assert.equal(custom.webhookType, "referral_visit");
  assert.equal(visitCard(classify("", "", null), MAC).meta["🖥️ Device"], "🖥️ Desktop · macOS");
  assert.equal(visitCard(classify("", "", null), { ...MAC, ua: "Googlebot/2.1" }).event, "🤖 Bot/crawler on photos-demo.fly.dev/");
});

test("visitCard: a remembered referral says so; a bounce is the same card", () => {
  const fresh = visitCard(classify("?r", "", null), { ...MAC, url: "https://photos-demo.fly.dev/?r" });
  assert.equal(fresh.event, "👀 New visitor from **Resume** on photos-demo.fly.dev/?r");
  assert.equal(fresh.meta["🔁 Referral"], undefined);
  assert.equal(fresh.meta["🔗 Params"], "?r");
  const back = classify("", "", "Resume", "2026-10-20T15:00:00Z");
  assert.equal(back.since, "2026-10-20T15:00:00Z");
  const card = visitCard(back, { ...MAC, timeZone: "America/Toronto" });
  assert.equal(card.event, "👀 Returning visitor from **Resume** on photos-demo.fly.dev/");
  assert.match(card.meta["🔁 Referral"], /^Resume, remembered from an earlier visit on .+ \(this link had none\)$/);
  assert.match(card.meta["🕒 Their clock"], /\(America\/Toronto\)$/);
  assert.equal(card.meta["🛤️ Path"], undefined);
  assert.equal(classify("", "", "Resume").since, null);
  assert.equal(visitCard(classify("", "", "Resume"), MAC).meta["🔁 Referral"], "Resume, remembered from an earlier visit (this link had none)");
  const bounce = visitCard(back, MAC, { bounceMs: 1400 });
  assert.equal(bounce.event, "👋 Returning visitor from **Resume** on photos-demo.fly.dev/ left after 1s");
  assert.equal(bounce.meta["⏱️ Time on page"], "1s");
  assert.equal(visitCard(classify("", "", null), MAC, { bounceMs: 3000 }).event, "👋 New visitor on photos-demo.fly.dev/ left after 3s");
  assert.equal(card.meta["📜 Scrolled"], undefined);  // only when measured
  assert.equal(visitCard(back, MAC, { scroll: { px: 0, pct: 0, viewportPx: 800 } }).meta["📜 Scrolled"], "no");
});

test("leaveCard: URL title, time on page, scroll depth", () => {
  const card = leaveCard(classify("?read=photos-case-study", "", null), { ...MAC, url: CASE_STUDY }, 134_000,
    { px: 4100, pct: 62, viewportPx: 800 });
  assert.equal(card.event, "🚪 Left photos.richardli.dev/?read=photos-case-study after 2m 14s");
  assert.deepEqual(card.meta, { "⏱️ Time on page": "2m 14s", "📜 Scrolled": "62% of the page (4,100 px)" });
  assert.equal(card.webhookType, "regular_visit");
  assert.equal(leaveCard(classify("?utm_source=chatgpt.com", "", null), MAC, 60_000, { px: 0, pct: 0, viewportPx: 800 })
    .webhookType, "ai_referral_visit");  // same colour as its visit card
});

test("scrubUrl / visitCard: no search text or photo ids leave the page", () => {
  assert.equal(scrubUrl("https://x.dev/?q=my+secret"), "https://x.dev/");
  assert.equal(scrubUrl("https://x.dev/?l&q=a&utm_source=b#h"), "https://x.dev/?l&utm_source=b#h");
  assert.equal(scrubUrl("https://x.dev/?utm_source=b&q=a#h"), "https://x.dev/?utm_source=b#h");
  assert.equal(scrubUrl("/photo/123?w=384"), "/photo/:id?w=384");
  const where = { ...MAC, url: "https://photos-demo.fly.dev/?q=my+secret&l", referrer: "https://www.google.com/search?q=other+secret" };
  const l = classify("?q=my+secret&l", "https://www.google.com/search?q=other+secret", null);
  const scroll = { px: 10, pct: 1, viewportPx: 800 };
  for (const card of [visitCard(l, where, { scroll }), visitCard(l, where, { bounceMs: 2000 }), leaveCard(l, where, 60_000, scroll)]) {
    assert.doesNotMatch(JSON.stringify(card), /secret/);
  }
  assert.equal(visitCard(l, where).event, "👀 New visitor from **LinkedIn** on photos-demo.fly.dev/?l");
});

// ---------------------------------------------------------------- startVisits() in a fake browser
// A fresh copy of the module per page load (its state is per page), fake timers for both setTimeout and Date.now, and a
// sessionStorage Map that a "reload" can share with the page before it.
type Beacon = { event: string; meta: Record<string, string>; webhookType: string; humanSignals: Record<string, unknown> };
let loads = 0;

async function openPage(href: string, { ua = MAC.ua, session = new Map<string, string>(), visible = true } = {}) {
  mock.timers.reset();
  mock.timers.enable({ apis: ["setTimeout", "Date"], now: 1_800_000_000_000 });
  const win = new Map<string, ((e: { isTrusted: boolean }) => void)[]>(), doc = new Map<string, (() => void)[]>();
  const on = <F>(m: Map<string, F[]>) => (type: string, fn: F) => { m.set(type, [...(m.get(type) ?? []), fn]); };
  const storage = (m: Map<string, string>) => ({ getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v); } });
  const blobs: Blob[] = [], replaced: string[] = [];
  const u = new URL(href);
  const page = { scrollHeight: 7413 };
  const document = { referrer: "", visibilityState: visible ? "visible" : "hidden", addEventListener: on(doc), scrollingElement: page };
  const globals = {
    window: {}, document, location: { href, search: u.search, pathname: u.pathname, hostname: u.hostname, hash: u.hash },
    history: { state: null, replaceState: (_s: unknown, _t: string, url: string) => { replaced.push(url); } },
    navigator: { userAgent: ua, platform: "MacIntel", webdriver: false, languages: ["en-CA"], plugins: { length: 5 },
      sendBeacon: (_url: string, b: Blob) => { blobs.push(b); return true; } },
    localStorage: storage(new Map()), sessionStorage: storage(session), screen: { width: 1512, height: 982 },
    outerWidth: 1512, outerHeight: 900, innerHeight: 800, scrollY: 0, addEventListener: on(win),
  };
  for (const [k, value] of Object.entries(globals)) Object.defineProperty(globalThis, k, { value, configurable: true, writable: true });
  const visits = await import(`../src/visits.ts?load=${++loads}`);
  visits.startVisits();
  const fire = (type: string, isTrusted = true) => { for (const fn of win.get(type) ?? []) fn({ isTrusted }); };
  return {
    replaced,
    tick: (ms: number) => mock.timers.tick(ms),
    scrollTo: (y: number) => { (globalThis as { scrollY: number }).scrollY = y; fire("scroll"); },
    fire,
    visibility: (state: "visible" | "hidden") => { document.visibilityState = state; for (const fn of doc.get("visibilitychange") ?? []) fn(); },
    beacons: async (): Promise<Beacon[]> => Promise.all(blobs.map(async (b) => JSON.parse(await b.text()))),
  };
}

test("startVisits: a bounce is exactly one card, whichever leave events fire", async () => {
  const p = await openPage(CASE_STUDY);
  p.tick(3000);
  p.visibility("hidden");  // mobile Safari: often the only event
  p.fire("pagehide");
  p.tick(60_000);
  const sent = await p.beacons();
  assert.deepEqual(sent.map((c) => c.event), ["👋 New visitor on photos.richardli.dev/?read=photos-case-study left after 3s"]);
  assert.equal(sent[0].meta["📜 Scrolled"], "no");
  assert.equal(typeof sent[0].humanSignals.msObserved, "number");
});

test("startVisits: visit card at 5 s, then one leave summary with the max scroll depth", async () => {
  const p = await openPage(CASE_STUDY);
  p.fire("wheel");
  p.scrollTo(4100);
  p.scrollTo(900);  // back up: the max stays
  p.tick(5000);
  p.tick(129_000);
  p.fire("pagehide");  // desktop: pagehide first this time
  p.visibility("hidden");
  const sent = await p.beacons();
  assert.deepEqual(sent.map((c) => c.event), ["👀 New visitor on photos.richardli.dev/?read=photos-case-study",
    "🚪 Left photos.richardli.dev/?read=photos-case-study after 2m 14s"]);
  assert.equal(sent[0].meta["📜 Scrolled"], "62% of the page (4,100 px)");  // 4100 / (7413 - 800)
  assert.deepEqual(sent[1].meta, { "⏱️ Time on page": "2m 14s", "📜 Scrolled": "62% of the page (4,100 px)" });
  assert.equal(sent[1].webhookType, "regular_visit");
  assert.equal(sent[1].humanSignals.scrolls, 1);
});

test("startVisits: scrolling before the first real input doesn't count; scrollbar and keys after it do", async () => {
  const p = await openPage(CASE_STUDY);
  p.scrollTo(3000);  // scroll restoration
  p.fire("wheel", false);  // a script's synthetic event
  p.scrollTo(3500);
  p.tick(5000);
  p.fire("keydown");  // then Page Down / the scrollbar: plain scroll events
  p.scrollTo(3200);
  p.tick(20_000);
  p.visibility("hidden");
  const [visit, left] = await p.beacons();
  assert.equal(visit.meta["📜 Scrolled"], "no");
  assert.equal(left.meta["📜 Scrolled"], "48% of the page (3,200 px)");
});

test("startVisits: left within the bounce window after the visit card: just that card", async () => {
  const p = await openPage(CASE_STUDY);
  p.tick(7000);
  p.visibility("hidden");
  p.fire("pagehide");
  assert.equal((await p.beacons()).length, 1);
});

test("startVisits: one leave summary per tab session; none for bots or never-seen tabs", async () => {
  const session = new Map<string, string>();
  const a = await openPage(CASE_STUDY, { session });
  a.tick(30_000);
  a.visibility("hidden");  // switched tabs...
  a.visibility("visible");
  a.tick(30_000);
  a.visibility("hidden");  // ...and back, then away again
  assert.deepEqual((await a.beacons()).map((c) => c.event[0] + c.event[1]), ["👀", "🚪"]);
  const b = await openPage("https://photos.richardli.dev/", { session });  // same tab, next page
  b.tick(30_000);
  b.fire("pagehide");
  assert.deepEqual((await b.beacons()).map((c) => c.event), ["👀 New visitor on photos.richardli.dev/"]);
  const bot = await openPage(CASE_STUDY, { ua: "Mozilla/5.0 (compatible; Googlebot/2.1)" });
  bot.tick(30_000);
  bot.visibility("hidden");
  assert.deepEqual((await bot.beacons()).map((c) => c.event), ["🤖 Bot/crawler on photos.richardli.dev/?read=photos-case-study"]);
  const background = await openPage(CASE_STUDY, { visible: false });  // Cmd+click, closed unseen
  background.tick(30_000);
  background.fire("pagehide");
  assert.equal((await background.beacons()).length, 1);
});

test("startVisits: tracking params leave the address bar, the writeup's own params stay; the title keeps them all", async () => {
  const p = await openPage("https://photos.richardli.dev/?read=photos-case-study&len=short&r");
  assert.deepEqual(p.replaced, ["/?read=photos-case-study&len=short"]);
  p.tick(5000);
  assert.equal((await p.beacons())[0].event, "👀 New visitor from **Resume** on photos.richardli.dev/?read=photos-case-study&len=short&r");
  const plain = await openPage(CASE_STUDY);
  assert.deepEqual(plain.replaced, []);
  mock.timers.reset();
});
