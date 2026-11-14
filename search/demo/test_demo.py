"""Model-free tests for the demo pieces.  run (from search/): .venv/bin/python -m pytest demo/test_demo.py -q"""
import io
import json
import os
import sqlite3
import sys
import tarfile
import time
import types
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "experiments")]

from engine import QMatrix, pca_basis, quantize_cols  # noqa: E402
from textenc import GemmaBPE, TokenTable, clean, write_pruned_q8, write_q4, write_q8  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
SGTK = os.path.join(ROOT, "android", "app", "src", "main", "assets", "models", "siglip2_tokenizer.bin")
FIXTURES = os.path.join(ROOT, "android", "app", "src", "test", "resources", "tokenizer_fixtures.json")


def unit(n, d, seed=0):
    X = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_qmatrix_matches_dense():
    X, v = unit(500, 64), unit(1, 64, 1)[0]
    q, s = quantize_cols(X)
    for M in (QMatrix(q, s, chunk=97), QMatrix(q, s, dense=True)):
        assert np.allclose(M @ v, X @ v, atol=0.02)
        assert M[3].shape == (64,) and M[[1, 2]].shape == (2, 64)
        assert np.allclose(M[[1, 2]] @ v, (M @ v)[[1, 2]], atol=1e-5)
        assert (M @ np.stack([v, v], 1)).shape == (500, 2)


def test_qmatrix_pca_reconstructs():
    X = unit(800, 32)
    B, mu = pca_basis(X, 32)
    q, s = quantize_cols((X - mu) @ B.T)
    M = QMatrix(q, s, B, mu)
    v = X[0]
    assert M.shape == (800, 32)
    assert np.corrcoef(M @ v, X @ v)[0, 1] > 0.99
    assert np.allclose(M[5], X[5], atol=0.05)


@pytest.mark.parametrize("fmt", ["q8", "pruned", "q4"])
def test_token_tables_roundtrip(tmp_path, fmt):
    W = np.random.default_rng(0).standard_normal((300, 64)).astype(np.float32)
    p = str(tmp_path / "t.bin")
    keep = np.arange(0, 300, 2)
    {"q8": lambda: write_q8(p, W), "pruned": lambda: write_pruned_q8(p, W, keep, fallback=0),
     "q4": lambda: write_q4(p, W, group=16)}[fmt]()
    T = TokenTable(p)
    ids = np.array([[0, 2, 4], [6, 8, 298]])
    rel = np.linalg.norm(T(ids) - W[ids], axis=-1) / np.linalg.norm(W[ids], axis=-1)
    assert rel.max() < (0.15 if fmt == "q4" else 0.02)
    if fmt == "pruned":  # a pruned id reads the fallback row
        assert np.allclose(T(np.array([1])), T(np.array([0])))


def test_clean_matches_open_clip_rules():
    assert clean("  Sunset over the BEACH!  ") == "sunset over the beach"
    assert clean("Tom &amp; Jerry_x") == "tom jerry x"


@pytest.mark.skipif(not (os.path.exists(SGTK) and os.path.exists(FIXTURES)), reason="android tokenizer assets not built")
def test_bpe_matches_open_clip_fixtures():
    bpe = GemmaBPE(SGTK)
    for f in json.load(open(FIXTURES)):
        assert bpe.encode(clean(f["text"])) == f["ids"], f["text"]


def test_tar_stream_parser_handles_long_names():
    import fetch_pass
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
        for name, data in (("PASS_dataset/5/abc.jpg", b"x" * 700), ("d/" + "y" * 150 + ".jpg", b"z" * 10)):
            ti = tarfile.TarInfo(name); ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()

    class Fake:
        pos = 0

        def read(self, n):
            b = raw[self.pos:self.pos + n]; self.pos += len(b); return b
    s = Fake()
    got = []
    for off, name, size, pad in fetch_pass.tar_members(s):
        got.append((name, s.read(size + pad)[:size]))
    assert got == [("PASS_dataset/5/abc.jpg", b"x" * 700), ("d/" + "y" * 150 + ".jpg", b"z" * 10)]


# ---------------------------------------------------------------- hosted-demo analytics (visits.py + demo_server guards)
import visits  # noqa: E402

AI_ENV = ("DISCORD_WEBHOOK_URL",)
SAME = {"sec-fetch-site": "same-origin"}


# 6 photos: two in Kyoto (one search, "find kyoto", returns exactly those), the rest elsewhere
PLACES = ["Kyoto, Japan", "Kyoto, Japan", "Paris, France", "Paris, France", "Lima, Peru", None]


class FakeText:
    """DemoEncoder look-alike: hashed unit vectors for text, no ONNX model."""
    name, has_text = "fake", True

    def __init__(self, dim):
        self.dim, self.text = dim, types.SimpleNamespace(_cache={})

    def texts(self, texts, bs=16):
        return np.stack([unit(1, self.dim, zlib.crc32(t.encode()))[0] for t in texts])


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """demo_server on a fake bundle: a real DemoSearcher over 6 random int8 vectors + a hashed text encoder, so
    search / browse / similar / the agent all run, and no model or real bundle is loaded."""
    import engine
    import photosearch.explain
    from photosearch import tools
    from photosearch.library import SCHEMA
    d = tmp_path_factory.mktemp("bundle")
    (d / "manifest.json").write_text('{"publishable": true}')
    db = sqlite3.connect(d / "library.sqlite")
    db.executescript(SCHEMA)  # photos + fts + its triggers, like a real bundle
    db.executemany("INSERT INTO photos(id, path, album, taken, place, width, height, ocr_done) VALUES (?,?,?,?,?,?,?,1)",
                   [(i, f"pass/{i}.jpg", "demo", 1.5e9 + i * 86400, p, 640, 480) for i, p in enumerate(PLACES, 1)])
    db.execute("CREATE TABLE credits (id INTEGER PRIMARY KEY, creator TEXT, license TEXT, license_url TEXT, "
               "flickr_url TEXT, source_url TEXT, source TEXT)")
    db.executemany("INSERT INTO credits(id, creator, license) VALUES (?,?,?)", [(i, f"user{i}", "CC BY 2.0") for i in range(1, 7)])
    db.commit()
    db.close()
    web = tmp_path_factory.mktemp("web")
    (web / "index.html").write_text("<!doctype html><body></body>")
    ids, X, enc = np.arange(1, 7, dtype=np.int64), QMatrix(*quantize_cols(unit(6, 16, 3))), FakeText(16)
    with pytest.MonkeyPatch.context() as mp:
        for k in AI_ENV:
            mp.delenv(k, raising=False)
        mp.setenv("DEMO_BUNDLE", str(d))
        mp.setenv("DEMO_WEB", str(web))
        mp.setenv("DEMO_ALLOWED_HOSTS", "testserver")
        mp.setenv("DEMO_CLIENT_IP_HEADER", "fly-client-ip")
        mp.setenv("DEMO_RATE_API", "100000")
        mp.setattr(engine, "open_bundle", lambda bundle, db_path=None, dense=False: engine.DemoSearcher(
            engine.DemoLibrary(bundle, db_path, enc), ids, X, None))
        mp.setattr(photosearch.explain, "Explainer", lambda s: None)
        mp.setattr(tools, "_ctx", tools._ctx)  # restored after the module, whatever tools.init does with the stub
        mp.setattr(tools, "_candidates", tools._candidates)
        sys.modules.pop("demo_server", None)
        import demo_server
        from fastapi.testclient import TestClient
        assert demo_server.EXECUTOR is not None
        yield demo_server, TestClient(demo_server.app)
        sys.modules.pop("demo_server", None)


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(visits, "post", lambda url, embed: out.append((url, embed)))
    for k in AI_ENV:
        monkeypatch.delenv(k, raising=False)
    return out


def test_track_is_a_noop_without_env(demo, sent):
    _, c = demo
    r = c.post("/api/track", json={"event": "👀 New visitor on photos.richardli.dev/"}, headers=SAME)
    assert r.status_code == 204 and not r.content and sent == []


def test_track_posts_and_enriches(demo, sent, monkeypatch):
    _, c = demo
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://hook/only")
    h = {**SAME, "fly-client-ip": "203.0.113.9", "fly-region": "nrt"}
    c.post("/api/track", json={"event": "👀 New visitor on x/", "meta": {"🔗 URL": "https://x/"}}, headers=h)
    c.post("/api/track", json={"event": "👀 New visitor from **ChatGPT** on x/?utm_source=chatgpt.com",
                               "webhookType": "ai_referral_visit"}, headers=h)
    c.post("/api/track", json={"event": "👀 New visitor on x/?promo", "meta": {"🔗 Params": "?promo"}}, headers=h)
    assert [u for u, _ in sent] == ["https://hook/only"] * 3  # one webhook for every visit type
    (_, regular), (_, ai), (_, referral) = sent
    assert regular["color"] == referral["color"] == visits.BLURPLE and ai["color"] == visits.TEAL
    assert regular["title"] == "👀 New visitor on x/"  # the browser's title, URL and all, as sent
    fields = {f["name"]: f["value"] for f in regular["fields"]}
    assert fields["🌐 IP"] == "203.0.113.9"
    assert fields["📍 Rough location"] == "Tokyo, Japan area (nearest Fly server: nrt)"
    assert "🧍 Human likelihood" not in fields  # no humanSignals sent: no score
    n = len(sent)
    c.post("/api/track", json={"event": "x"}, headers={"fly-client-ip": "203.0.113.9"})  # no Sec-Fetch-Site: not a page
    c.post("/api/track", json={"event": "x"}, headers={"sec-fetch-site": "cross-site"})
    c.post("/api/track", content=b"[1]", headers={**SAME, "content-type": "application/json"})
    c.post("/api/track", json={"event": "x"}, headers={**SAME, "host": "localhost"})
    assert len(sent) == n


HUMAN = {"webdriver": False, "languagesCount": 2, "screenWidth": 1512, "screenHeight": 982, "outerWidth": 1512,
         "outerHeight": 900, "pluginsCount": 5, "isMobile": False, "pointerMoves": 40, "touches": 0, "scrolls": 3,
         "keyPresses": 0, "wasVisible": True, "interactedEarlier": False, "msObserved": 5000}
SAFARI = {"user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15",
          "accept-language": "en-CA,en;q=0.9"}


def test_human_score():
    assert visits.score_human(HUMAN, SAFARI) == (90, "likely human", ["+25 mouse moved", "+15 scrolled"])
    still = {**HUMAN, "pointerMoves": 0, "scrolls": 0, "msObserved": 7000}
    assert visits.score_human(still, SAFARI)[:2] == (40, "unsure")  # read without touching: not branded a bot
    headless = {**HUMAN, "webdriver": True, "outerWidth": 0, "outerHeight": 0, "pluginsCount": 0, "pointerMoves": 0,
                "scrolls": 0}
    chrome = {"user-agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 HeadlessChrome/140.0 Safari/537.36"}
    score, label, why = visits.score_human(headless, chrome)
    assert (score, label) == (0, "likely bot") and "-50 webdriver flag (automated browser)" in why
    assert visits.score_human({"pointerMoves": "9", "webdriver": "yes"}, SAFARI)[0] == 50  # junk counts as unknown


def test_track_adds_human_score(demo, sent, monkeypatch):
    _, c = demo
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://hook/only")
    c.post("/api/track", json={"event": "👀 New visitor on photos.richardli.dev/", "humanSignals": HUMAN},
           headers={**SAME, **SAFARI})
    fields = {f["name"]: f for f in sent[0][1]["fields"]}
    assert fields["🧍 Human likelihood"]["value"] == "**90/100** (likely human)"
    assert fields["🧾 Why"]["value"] == "+25 mouse moved, +15 scrolled" and fields["🧾 Why"]["inline"] is False


def test_track_leave_summary(demo, sent, monkeypatch):
    """The browser's one leave card per tab (web/src/visits.ts leaveCard): passed through like a visit card."""
    _, c = demo
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://hook/only")
    c.post("/api/track", json={"event": "🚪 Left photos.richardli.dev/?read=photos-case-study after 2m 14s",
                               "meta": {"⏱️ Time on page": "2m 14s", "📜 Scrolled": "62% of the page (4,100 px)"},
                               "webhookType": "regular_visit", "humanSignals": {**HUMAN, "msObserved": 134000}},
           headers={**SAFARI, **SAME, "fly-client-ip": "203.0.113.9"})
    (_, card), = sent
    assert card["title"] == "🚪 Left photos.richardli.dev/?read=photos-case-study after 2m 14s"
    assert card["color"] == visits.BLURPLE
    fields = {f["name"]: f["value"] for f in card["fields"]}
    assert fields["⏱️ Time on page"] == "2m 14s" and fields["📜 Scrolled"] == "62% of the page (4,100 px)"
    assert fields["🧍 Human likelihood"] == "**90/100** (likely human)" and fields["🌐 IP"] == "203.0.113.9"


def test_visit_type_matches_transit():
    vt = visits.visit_type
    assert vt("👀 New visitor on /", {}, None) == "regular_visit"
    assert vt("👀 New visitor on /", {}, "regular_visit") == "regular_visit"
    case_study = {"🔗 URL": "https://photos.richardli.dev/?read=photos-case-study"}  # the app's own param, not a referral
    assert vt("👀 New visitor on photos.richardli.dev/?read=photos-case-study", case_study, "regular_visit") == "regular_visit"
    assert vt("👀 New visitor from **LinkedIn**", {}, None) == "referral_visit"
    assert vt("👀 New visitor — CUSTOM REFERRAL from **X**", {}, None) == "referral_visit"
    assert vt("👋 Quick bounce on /", {"🔗 URL": "https://x/?q"}, None) == "referral_visit"
    assert vt("x", {}, "ai_referral_visit") == "ai_referral_visit"


@pytest.mark.parametrize("ua,kind", [
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; ChatGPT-User/1.0; +https://openai.com/bot", "user"),
    ("Mozilla/5.0 (compatible; Claude-User/1.0; +Claude-User@anthropic.com)", "user"),
    ("Mozilla/5.0 (compatible; Perplexity-User/1.0)", "user"),
    ("Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)", "search"),
    ("Mozilla/5.0 (compatible; Claude-SearchBot/1.0)", "search"),
    ("Mozilla/5.0 (compatible; PerplexityBot/1.0)", "search"),
    ("Mozilla/5.0 (compatible; GPTBot/1.2; +https://openai.com/gptbot)", "training"),
    ("Mozilla/5.0 (compatible; ClaudeBot/1.0; +claudebot@anthropic.com)", "training"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15", None),
])
def test_ai_fetcher_classification(demo, sent, monkeypatch, capsys, ua, kind):
    assert (visits.match_ai_fetcher(ua) or (None, None, None))[2] == kind
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://hook/only")
    _, c = demo
    assert c.get("/api/stats?q=secret", headers={"user-agent": ua}).status_code == 200
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith('{"type": "ai_fetch"')]
    assert [x["kind"] for x in lines] == ([kind] if kind else [])
    assert all(x["page"] == "testserver/api/stats" for x in lines)  # host + path; q= (search text) dropped
    assert len(sent) == (kind == "user")
    if sent:
        assert sent[0][0] == "https://hook/only" and sent[0][1]["color"] == visits.TEAL


def test_ai_fetch_names_host_path_and_scrubbed_query(demo, sent, monkeypatch, capsys):
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://hook/only")
    _, c = demo
    ua = {"user-agent": "Mozilla/5.0 (compatible; Claude-User/1.0; +Claude-User@anthropic.com)"}
    c.get("/?read=photos-case-study&q=my+secret&len=short", headers=ua)
    c.get("/api/similar/3?q=other+secret&mode=place", headers=ua)
    out = capsys.readouterr().out
    assert "secret" not in out and "secret" not in json.dumps(sent)
    lines = [json.loads(x) for x in out.splitlines() if x.startswith('{"type": "ai_fetch"')]
    assert [x["page"] for x in lines] == ["testserver/?read=photos-case-study&len=short",
                                          "testserver/api/similar/:id?mode=place"]
    card = sent[0][1]
    assert card["title"] == "🔎 Claude-User read testserver/?read=photos-case-study&len=short for someone"
    assert {f["name"]: f["value"] for f in card["fields"]}["📄 Page"] == "testserver/?read=photos-case-study&len=short"
    assert visits.page_label("Photos.RichardLi.dev", "/", "q=a&%71=b&r") == "photos.richardli.dev/?r"
    assert visits.page_label("photos-demo.fly.dev", "/", "q=a") == "photos-demo.fly.dev/"


def test_csp_stays_same_origin(demo):
    _, c = demo
    for r in (c.get("/api/stats"), c.post("/api/track", json={"event": "x"}, headers=SAME)):
        csp = r.headers["content-security-policy"]
        assert "connect-src 'self';" in csp and "script-src 'self';" in csp, csp


def test_healthz_still_exempt_from_host_check(demo):
    _, c = demo
    assert c.get("/healthz", headers={"host": "10.0.0.5:8080"}).status_code == 200
    assert c.get("/api/stats", headers={"host": "10.0.0.5:8080"}).status_code == 421
    assert c.post("/api/track", json={"event": "x"}, headers={**SAME, "host": "evil.example"}).status_code == 421


# ---------------------------------------------------------------- per-visitor sandboxes (albums + trash)
KYOTO = {1, 2}


def visitor(demo, n, **kw):
    """A browser of its own: own cookie jar, own client IP."""
    from fastapi.testclient import TestClient
    return TestClient(demo[0].app, headers={"fly-client-ip": f"198.51.100.{n}"}, **kw)


def say(c, text, sid=None):
    r = c.post("/api/agent/message", json={"text": text, **({"session_id": sid} if sid else {})})
    assert r.status_code == 200, r.text
    return r.json()


def trash_kyoto(c):
    """'find kyoto' -> 'delete these' -> preview; returns (session_id, pending)."""
    sid = say(c, "find kyoto")["session_id"]
    out = say(c, "delete these", sid)
    assert set(out["pending"]["photo_ids"]) == KYOTO, out
    return sid, out["pending"]


def ids_of(r):
    assert r.status_code == 200, r.text
    return {x["id"] for x in r.json()["results"]}


def names(c):
    return [a["name"] for a in c.get("/api/albums").json()["albums"]]


def test_stats_say_agent_writes_with_a_sandbox(demo):
    demo_block = demo[1].get("/api/stats").json()["demo"]
    assert demo_block["agent_writes"] is True and demo_block["sandbox_minutes"] == 30


def test_sandbox_cookie_only_from_the_agent(demo):
    c = visitor(demo, 30)
    for r in (c.get("/api/stats"), c.get("/api/search?q=sunset"), c.get("/api/albums"), c.get("/api/trash")):
        assert r.status_code == 200 and "set-cookie" not in r.headers  # reading never hands out an id
    r = c.post("/api/agent/message", json={"text": "help"})
    sc = r.headers["set-cookie"]
    assert sc.startswith("demo_sbx=") and "httponly" in sc.lower() and "path=/" in sc.lower()
    assert "samesite=lax" in sc.lower() and "secure" not in sc.lower()  # plain http (local): no Secure
    assert len(c.cookies["demo_sbx"]) == 22 and r.headers["cache-control"] == "no-store"
    assert "set-cookie" not in c.post("/api/agent/message", json={"text": "help"}).headers  # issued once
    h = visitor(demo, 31).post("/api/agent/message", json={"text": "help"}, headers={"x-forwarded-proto": "https"})
    assert "secure" in h.headers["set-cookie"].lower()
    bad = visitor(demo, 32, cookies={"demo_sbx": "../../etc/passwd"})
    assert bad.post("/api/agent/message", json={"text": "help"}).headers["set-cookie"].startswith("demo_sbx=")
    assert not demo[0].SANDBOXES.boxes.get("../../etc/passwd")


def test_visitors_have_private_albums_and_trash(demo):
    ds, _ = demo
    a, b, nobody = visitor(demo, 1), visitor(demo, 2), visitor(demo, 3)
    assert "Trip" in say(a, "album: Trip")["reply"]
    assert names(a) == ["Trip"] and names(b) == [] and names(nobody) == []
    say(b, "album: Other")
    assert names(a) == ["Trip"] and names(b) == ["Other"]
    aid = a.get("/api/albums").json()["albums"][0]["id"]
    assert a.get(f"/api/albums/{aid}").json()["album"]["name"] == "Trip"
    assert nobody.get(f"/api/albums/{aid}").status_code == 404  # no sandbox: the pristine library has no albums
    say(a, "rename Trip to Holiday")
    assert names(a) == ["Holiday"] and names(b) == ["Other"]

    sid, p = trash_kyoto(a)
    assert a.get("/api/trash").json()["total"] == 0  # a preview changes nothing
    r = a.post("/api/agent/confirm", json={"session_id": sid, "pending_id": p["id"]})
    assert r.status_code == 200, r.text
    t = a.get("/api/trash").json()
    assert t["ok"] and t["total"] == 2 and {x["id"] for x in t["photos"]} == KYOTO and t["photos"][0]["reason"]
    assert b.get("/api/trash").json()["total"] == 0 and nobody.get("/api/trash").json()["total"] == 0

    # the shared library never saw any of it: no albums, no trash, not even an audit row
    db = sqlite3.connect(os.path.join(ds.STATE, "library.sqlite"))
    assert db.execute("SELECT (SELECT count(*) FROM albums), (SELECT count(*) FROM audit_log), "
                      "(SELECT count(*) FROM photos WHERE deleted_at IS NOT NULL)").fetchone() == (0, 0, 0)


def test_trashed_photos_vanish_for_that_visitor_only(demo):
    a, b = visitor(demo, 4), visitor(demo, 5)
    say(a, "album: Everything")
    aid = a.get("/api/albums").json()["albums"][0]["id"]
    assert a.get(f"/api/albums/{aid}").json()["album"]["count"] == 6
    sid, p = trash_kyoto(a)
    undo = a.post("/api/agent/confirm", json={"session_id": sid, "pending_id": p["id"]}).json()["undo"]

    for c, gone in ((a, KYOTO), (b, set())):
        assert ids_of(c.get("/api/search?q=kyoto")) == KYOTO - gone          # place filter path
        assert ids_of(c.get("/api/search?q=a+red+bicycle")) == set(range(1, 7)) - gone  # ranked path
        assert ids_of(c.get("/api/similar/3")) == set(range(1, 7)) - gone - {3}
        assert ids_of(c.get("/api/similar/3?mode=place")) == set(range(1, 7)) - gone - {3}
        br = c.get("/api/browse").json()
        assert set(br["ids"]) == set(range(1, 7)) - gone and br["total"] == 6 - len(gone)
        ask = c.post("/api/ask", json={"question": "kyoto"}).json()
        assert {x["id"] for x in ask["results"]} == KYOTO - gone
    assert a.get(f"/api/albums/{aid}").json()["album"]["count"] == 4
    assert {x["id"] for x in a.get(f"/api/albums/{aid}").json()["photos"]} == {3, 4, 5, 6}
    assert say(a, "find kyoto")["reply"].startswith("Nothing matched")  # the agent's own search agrees

    r = a.post("/api/agent/undo", json={"session_id": sid, "undo_id": undo["id"]})
    assert r.status_code == 200 and "restored" in r.json()["reply"]
    assert ids_of(a.get("/api/search?q=kyoto")) == KYOTO and a.get("/api/browse").json()["total"] == 6
    assert a.get(f"/api/albums/{aid}").json()["album"]["count"] == 6 and a.get("/api/trash").json()["total"] == 0


def test_nobody_can_confirm_or_undo_another_visitors_action(demo):
    a, b = visitor(demo, 6), visitor(demo, 7)
    sid, p = trash_kyoto(a)
    for path, body in (("confirm", {"pending_id": p["id"]}), ("cancel", {"pending_id": p["id"]}),
                       ("undo", {"undo_id": "u_any"})):
        r = b.post(f"/api/agent/{path}", json={"session_id": sid, **body})
        assert r.status_code == 404, (path, r.text)
    assert say(b, "show trash", sid)["session_id"] != sid  # someone else's session id: b just gets a new one
    assert a.get("/api/trash").json()["total"] == 0 and b.get("/api/trash").json()["total"] == 0

    r = a.post("/api/agent/confirm", json={"session_id": sid, "pending_id": p["id"]})  # still a's to confirm
    assert r.status_code == 200 and a.get("/api/trash").json()["total"] == 2
    u = r.json()["undo"]["id"]
    assert b.post("/api/agent/undo", json={"session_id": sid, "undo_id": u}).status_code == 404
    assert a.get("/api/trash").json()["total"] == 2
    assert a.post("/api/agent/undo", json={"session_id": sid, "undo_id": u}).status_code == 200
    assert a.get("/api/trash").json()["total"] == 0


def test_cleanup_stays_off(demo):
    reply = say(visitor(demo, 8), "clean up duplicates")["reply"]
    assert "cleanup suggestions are off in the public demo" in reply
    assert demo[0].demo_call("some_future_tool", {})["error"].startswith("some future tool is turned off")


def test_sandboxes_expire_and_get_evicted(demo, monkeypatch):
    ds, _ = demo
    SB = ds.SANDBOXES
    a = visitor(demo, 10)
    say(a, "album: Soon gone")
    box = SB.boxes[a.cookies["demo_sbx"]]
    f = os.path.join(box.dir, "library.sqlite")
    assert os.path.isfile(f) and os.path.dirname(box.dir) == SB.root
    tables = {r[0] for r in sqlite3.connect(f).execute("SELECT name FROM sqlite_master")}
    assert "albums" in tables and "credits" not in tables and "fts" not in tables  # the slim copy

    t0 = time.time()
    monkeypatch.setattr(SB, "clock", lambda: t0 + ds.SANDBOX_TTL_S - 60)
    assert names(a) == ["Soon gone"]  # 29 min idle: still there, and this read counts as activity
    monkeypatch.setattr(SB, "clock", lambda: t0 + 2 * ds.SANDBOX_TTL_S)
    assert names(a) == [] and a.get("/api/trash").json()["total"] == 0  # 31 min idle: pristine again
    assert a.cookies["demo_sbx"] not in SB.boxes and not os.path.exists(box.dir) and not SB.boxes

    monkeypatch.setattr(SB, "cap", 2)  # least recently used goes first, files and all
    vs = [visitor(demo, 20 + i) for i in range(3)]
    for i, c in enumerate(vs):
        say(c, f"album: A{i}")
    dirs = [SB.boxes[c.cookies["demo_sbx"]].dir for c in vs[1:]]
    assert len(SB.boxes) == 2 and vs[0].cookies["demo_sbx"] not in SB.boxes
    assert names(vs[0]) == [] and names(vs[1]) == ["A1"] and names(vs[2]) == ["A2"]
    assert all(os.path.isdir(d) for d in dirs) and len(os.listdir(SB.root)) == 2

    monkeypatch.setattr(SB, "cap", 50)
    monkeypatch.setattr(SB, "per_ip", 2)  # one client minting cookies only pushes out its own sandboxes
    same = [visitor(demo, 99) for _ in range(3)]
    for i, c in enumerate(same):
        say(c, f"album: S{i}")
    assert names(same[0]) == [] and names(same[1]) == ["S1"] and names(same[2]) == ["S2"]
    assert names(vs[1]) == ["A1"] and names(vs[2]) == ["A2"] and len(os.listdir(SB.root)) == 4


def test_a_full_sandbox_refuses_more_writes(demo, monkeypatch):
    c = visitor(demo, 40)
    say(c, "album: First")
    monkeypatch.setattr(demo[0], "SANDBOX_MAX_BYTES", 1024)
    assert "is full" in say(c, "album: Second")["reply"]
    assert names(c) == ["First"]  # reads still work


def test_concurrent_requests_keep_each_visitors_view(demo):
    from concurrent.futures import ThreadPoolExecutor
    a, b = visitor(demo, 50), visitor(demo, 51)
    sid, p = trash_kyoto(a)
    assert a.post("/api/agent/confirm", json={"session_id": sid, "pending_id": p["id"]}).status_code == 200
    jobs = [(c, want) for _ in range(12) for c, want in ((a, set()), (b, KYOTO))]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda j: ids_of(j[0].get("/api/search?q=kyoto")), jobs))
    assert got == [want for _, want in jobs]


# ---------------------------------------------------------------- direct album / trash routes (drag and drop, photo menu)
def post(c, path, body, code=200):
    r = c.post(path, json=body)
    assert r.status_code == code, (path, r.status_code, r.text)
    return r.json()


def confirmed(c, path, body):
    """What the web app does for a destructive tool: the dry run, then the identical call with its confirm_token."""
    dry = post(c, path, {**body, "dry_run": True})
    assert dry["dry_run"] is True and dry["confirm_token"], dry
    return post(c, path, {**body, "dry_run": False, "confirm_token": dry["confirm_token"]})


def shared_library(ds):
    """(albums, audit rows, trashed photos) in the library everyone shares: always (0, 0, 0)."""
    db = sqlite3.connect(os.path.join(ds.STATE, "library.sqlite"))
    try:
        return db.execute("SELECT (SELECT count(*) FROM albums), (SELECT count(*) FROM audit_log), "
                          "(SELECT count(*) FROM photos WHERE deleted_at IS NOT NULL)").fetchone()
    finally:
        db.close()


WRITE_PATHS = ("/api/albums", "/api/albums/1/add", "/api/albums/1/remove", "/api/albums/1/delete", "/api/trash",
               "/api/trash/restore", "/api/trash/purge")


def test_write_routes_issue_the_sandbox_cookie(demo):
    ds, _ = demo
    c = visitor(demo, 60)
    r = c.post("/api/albums", json={"name": "Mine", "photo_ids": [1]})
    assert r.status_code == 200 and r.json()["album"]["name"] == "Mine", r.text
    sc = r.headers["set-cookie"].lower()
    assert sc.startswith("demo_sbx=") and "httponly" in sc and "path=/" in sc and "samesite=lax" in sc
    assert r.headers["cache-control"] == "no-store"
    box = ds.SANDBOXES.boxes[c.cookies["demo_sbx"]]
    assert box.ip == "198.51.100.60" and names(c) == ["Mine"]  # made for this client's IP (the per-IP limit applies)
    assert "set-cookie" not in c.post("/api/trash/restore", json={"photo_ids": [1]}).headers  # issued once
    for path in WRITE_PATHS:  # every write route hands one out, even when the request itself is refused
        assert visitor(demo, 61).post(path, json={}).headers["set-cookie"].startswith("demo_sbx="), path
    fresh = visitor(demo, 61)
    for r in (fresh.get("/api/albums"), fresh.get("/api/trash"), fresh.post("/api/albums/x/add", json={}),
              fresh.post("/api/ask", json={"question": "kyoto"})):
        assert "set-cookie" not in r.headers, r.request.url  # reads and other routes never do
    https = visitor(demo, 62).post("/api/albums", json={"name": "S"}, headers={"x-forwarded-proto": "https"})
    assert "secure" in https.headers["set-cookie"].lower()


def test_write_routes_keep_visitors_apart(demo):
    ds, _ = demo
    a, b, nobody = visitor(demo, 63), visitor(demo, 64), visitor(demo, 65)
    made = post(a, "/api/albums", {"name": "Kyoto", "photo_ids": sorted(KYOTO)})
    aid = made["album"]["id"]
    assert made["added"] == 2 and names(a) == ["Kyoto"] and names(b) == [] and names(nobody) == []
    out = post(a, f"/api/albums/{aid}/add", {"photo_ids": [2, 3]})
    assert out["added"] == 1 and out["added_ids"] == [3]  # the undo takes out only 3
    assert post(a, "/api/albums", {"name": "kyoto"}, 409)["detail"].startswith("an album named")

    # b can't reach a's album, and a's confirm token means nothing in b's sandbox
    assert b.post(f"/api/albums/{aid}/add", json={"photo_ids": [4]}).status_code == 404
    dry = post(a, f"/api/albums/{aid}/remove", {"photo_ids": [3], "dry_run": True})
    assert b.post(f"/api/albums/{aid}/remove", json={"photo_ids": [3], "dry_run": False,
                                                    "confirm_token": dry["confirm_token"]}).status_code == 404
    assert b.post("/api/trash", json={"photo_ids": [1], "reason": "x", "dry_run": False,
                                      "confirm_token": dry["confirm_token"]}).status_code == 400
    assert a.get(f"/api/albums/{aid}").json()["album"]["count"] == 3 and b.get("/api/trash").json()["total"] == 0

    out = post(a, f"/api/albums/{aid}/remove", {"photo_ids": [3], "dry_run": False, "confirm_token": dry["confirm_token"]})
    assert out["removed"] == 1 and a.get(f"/api/albums/{aid}").json()["album"]["count"] == 2
    assert post(a, f"/api/albums/{aid}/remove", {"photo_ids": [3], "dry_run": False})["removed"] == 0  # already out
    assert "confirm_token" in post(a, f"/api/albums/{aid}/remove", {"photo_ids": [2], "dry_run": False}, 400)["detail"]
    assert confirmed(a, f"/api/albums/{aid}/delete", {})["deleted"] is True and names(a) == []
    assert shared_library(ds) == (0, 0, 0)  # the shared library never saw any of it


def test_trash_through_the_routes_hides_photos_from_that_visitor_only(demo):
    a, b = visitor(demo, 66), visitor(demo, 67)
    body = {"photo_ids": sorted(KYOTO), "reason": "Moved by you"}
    dry = post(a, "/api/trash", {**body, "dry_run": True})
    assert dry["would_trash"] == 2 and a.get("/api/trash").json()["total"] == 0  # a dry run changes nothing
    assert "confirm_token" in post(a, "/api/trash", {**body, "dry_run": False}, 400)["detail"]  # no token: refused
    out = post(a, "/api/trash", {**body, "dry_run": False, "confirm_token": dry["confirm_token"]})
    assert out["trashed"] == 2

    for c, gone in ((a, KYOTO), (b, set())):
        assert ids_of(c.get("/api/search?q=kyoto")) == KYOTO - gone
        assert ids_of(c.get("/api/search?q=a+red+bicycle")) == set(range(1, 7)) - gone
        assert ids_of(c.get("/api/similar/3")) == set(range(1, 7)) - gone - {3}
        br = c.get("/api/browse").json()
        assert set(br["ids"]) == set(range(1, 7)) - gone and br["total"] == 6 - len(gone)
    t = a.get("/api/trash").json()
    assert t["total"] == 2 and {p["id"] for p in t["photos"]} == KYOTO and t["photos"][0]["reason"] == "Moved by you"
    assert b.get("/api/trash").json()["total"] == 0

    assert post(a, "/api/trash/restore", {"photo_ids": sorted(KYOTO)})["restored"] == 2  # the toast's undo
    assert ids_of(a.get("/api/search?q=kyoto")) == KYOTO and a.get("/api/browse").json()["total"] == 6

    # Delete forever: dry run -> token, only the given photo, and it stays gone (for a only)
    confirmed(a, "/api/trash", {"photo_ids": [1, 2], "reason": "Moved by you"})
    out = confirmed(a, "/api/trash/purge", {"photo_ids": [1]})
    assert out["purged"] == 1 and out["photo_ids"] == [1]
    assert post(a, "/api/trash/restore", {"photo_ids": [1, 2]})["restored"] == 1  # 1 can't come back
    assert ids_of(a.get("/api/search?q=kyoto")) == {2} and ids_of(b.get("/api/search?q=kyoto")) == KYOTO


def test_a_visitor_without_a_cookie_cant_write(demo, monkeypatch):
    import re
    ds, _ = demo
    boxes = set(ds.SANDBOXES.boxes)
    # the routes themselves never write without a visitor id: with no cookie issued, every write is refused
    monkeypatch.setattr(ds, "_WRITE_ROUTES", re.compile(r"(?!)"))
    c = visitor(demo, 68)
    for path, body in (("/api/albums", {"name": "Nope"}), ("/api/albums/1/add", {"photo_ids": [1]}),
                       ("/api/trash", {"photo_ids": [1], "reason": "x"}), ("/api/trash/restore", {"photo_ids": [1]}),
                       ("/api/trash/purge", {"photo_ids": [1]})):
        r = c.post(path, json=body)
        assert r.status_code == 503 and "set-cookie" not in r.headers, (path, r.text)
    assert set(ds.SANDBOXES.boxes) == boxes and not c.cookies
    monkeypatch.undo()

    # a cross-site POST is refused before anything runs
    r = visitor(demo, 69).post("/api/albums", json={"name": "x"}, headers={"sec-fetch-site": "cross-site"})
    assert r.status_code == 403 and "set-cookie" not in r.headers
    # without its cookie, nobody reaches a visitor's sandbox: a cookie-less request starts a fresh, empty one
    a = visitor(demo, 70)
    post(a, "/api/albums", {"name": "Theirs"})
    confirmed(a, "/api/trash", {"photo_ids": [5], "reason": "x"})
    other = visitor(demo, 70)  # same IP, no cookie
    assert names(other) == [] and other.get("/api/trash").json()["total"] == 0
    post(other, "/api/trash/restore", {"photo_ids": [5]})
    assert other.cookies["demo_sbx"] != a.cookies["demo_sbx"]
    assert names(a) == ["Theirs"] and a.get("/api/trash").json()["total"] == 1
    assert shared_library(ds) == (0, 0, 0)


def test_write_routes_keep_the_size_cap_and_rate_limit(demo, monkeypatch):
    ds, _ = demo
    c = visitor(demo, 71)
    post(c, "/api/albums", {"name": "First"})
    monkeypatch.setattr(ds, "SANDBOX_MAX_BYTES", 1024)
    assert "is full" in post(c, "/api/albums", {"name": "Second"}, 507)["detail"]
    assert names(c) == ["First"]  # reads still work
    monkeypatch.undo()
    monkeypatch.setitem(ds.RATE, "api", 2)
    d = visitor(demo, 72)
    codes = [d.post("/api/albums", json={"name": f"N{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]
