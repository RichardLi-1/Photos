#!/usr/bin/env python3
"""Benchmark the agent's local planner model where it will run (the Fly machine). Plain-text report.

    fly ssh console -C "python /app/demo/bench_llm.py"
    python search/demo/bench_llm.py --model path/to/model.gguf          # anywhere with llama-cpp-python

Loads the model exactly as the server would (search/llm_planner.py: mmap'd weights, 8-bit KV cache, n_ctx 3072), then
plans ~10 representative commands twice each against a canned library (no real tools run, nothing changes):
first call = the system prefix is cached but this request is new; warm = the same request again (whole prompt cached,
generation only). Reports load time, RSS, per-command latency, tokens, whether each plan was valid and matched the
expected tool, and whether it would have beaten the server's 25 s budget.

Memory: this is a second process. If the server already has the model loaded (DEMO_AGENT_LLM=1), the weights are
shared through the page cache but the KV cache and buffers are not; the script refuses to start when MemAvailable is
too low (override with --force).
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(HERE),):  # /app (image) or search/ (repo): llm_planner, mock_agent, photosearch
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import llm_planner as L  # noqa: E402
import mock_agent as M  # noqa: E402

DEMO_ALLOWED = {"search_photos", "get_photos", "explain_photo", "list_albums", "get_album", "list_trash",
                "create_album", "rename_album", "delete_album", "add_to_album", "remove_from_album", "trash_photos",
                "restore_photos"}  # what the hosted demo allows (no cleanup, no purge)

# (command, expected tool somewhere in the plan, photos on screen?)
COMMANDS = [
    ("make an album of beach photos called Summer", "create_album", False),
    ("put the sunset ones in an album", "create_album", False),
    ("delete the blurry screenshots", "trash_photos", False),
    ("show my albums", "list_albums", False),
    ("restore everything I deleted", "restore_photos", False),
    ("add these to my japan album", "add_to_album", True),
    ("ok get rid of these", "trash_photos", True),
    ("can u rename japan trip to Tokyo 2024", "rename_album", False),
    ("i want all my dog pics together somewhere", "create_album", False),
    ("whats in the bin", "list_trash", False),
]


class BenchCtx(M.Context):
    """Canned read-only results shaped like photosearch.tools output (24 search hits, 2 albums, 5 trashed)."""

    def __init__(self, shown: bool):
        photos = [{"id": 1000 + i, "date": f"2024-07-{i % 28 + 1:02d} 18:30", "place": "Sydney, Australia",
                   **({"text": "SALE 50% OFF receipt"} if i % 7 == 0 else {})} for i in range(24)]
        self.canned = {
            "list_albums": {"ok": True, "albums": [{"id": 1, "name": "Japan trip", "count": 42, "cover": 1003},
                                                   {"id": 2, "name": "Dogs", "count": 7, "cover": 1004}]},
            "search_photos": {"ok": True, "count": len(photos), "results": photos},
            "list_trash": {"ok": True, "total": 5, "photos": [{"id": 2000 + i, "reason": "blurry"} for i in range(5)]},
            "get_album": {"ok": True, "album": {"id": 1, "name": "Japan trip", "count": 42}, "photos": photos[:10]},
            "get_photos": {"ok": True, "photos": photos[:5]},
        }
        super().__init__("bench", [], [1000 + i for i in range(12)] if shown else [],
                         lambda tool, args=None, d=None: self.canned.get(tool, {"ok": True}))


def mem() -> dict:
    out = {}
    for path, keys in (("/proc/self/status", ("VmRSS", "VmHWM", "RssAnon", "RssFile")),
                       ("/proc/meminfo", ("MemTotal", "MemAvailable", "SwapTotal"))):
        try:
            with open(path) as f:
                for line in f:
                    k = line.split(":")[0]
                    if k in keys:
                        out[k] = int(line.split()[1]) / 1024
        except OSError:
            pass
    if "VmRSS" not in out:  # macOS: peak RSS only
        import resource
        out["VmHWM"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return out


def cpu_times() -> tuple[int, int] | None:
    """(total, steal) jiffies from /proc/stat: steal = time the hypervisor gave our vCPUs to someone else."""
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v[:8]), v[7]
    except (OSError, IndexError, ValueError):
        return None


def throttle() -> dict:
    out = {}
    for path in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat"):
        try:
            with open(path) as f:
                for line in f:
                    k, v = line.split()
                    if k in ("nr_throttled", "throttled_usec", "throttled_time"):
                        out[k] = int(v)
            break
        except (OSError, ValueError):
            continue
    return out


def env_report(model: str, threads: int):
    print(f"python {platform.python_version()} on {platform.platform()}")
    cpus = L._cpus()
    flags, name = "", ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name") and not name:
                    name = line.split(":", 1)[1].strip()
                if line.startswith("flags") and not flags:
                    have = set(line.split(":", 1)[1].split())
                    flags = " ".join(x for x in ("avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni") if x in have)
    except OSError:
        pass
    print(f"cpus available: {cpus}  {name}  [{flags}]")
    try:
        print("cgroup cpu.max:", open("/sys/fs/cgroup/cpu.max").read().strip())
    except OSError:
        pass
    m = mem()
    if "MemTotal" in m:
        print(f"memory: total {m['MemTotal']:.0f} MB, available {m['MemAvailable']:.0f} MB, swap {m.get('SwapTotal', 0):.0f} MB")
    print(f"model: {model} ({os.path.getsize(model) / 1e9:.2f} GB)  threads: {threads}")
    try:
        import llama_cpp
        print(f"llama-cpp-python {llama_cpp.__version__}")
        info = llama_cpp.llama_print_system_info()
        print("llama.cpp:", (info.decode() if isinstance(info, bytes) else str(info)).strip())
    except Exception as e:  # noqa: BLE001
        sys.exit(f"llama_cpp not importable: {type(e).__name__}: {e}")


def fmt_trace(trace: list[dict]) -> str:
    return " | ".join(f"p{t['prompt_tokens']}/c{t['cached_tokens']} pre {t['prefill_s']:.1f}s "
                      f"g{t['gen_tokens']} {t['total_s']:.1f}s" for t in trace)


def run_one(planner: L.LlmPlanner, cmd: str, shown: bool) -> dict:
    ctx = BenchCtx(shown)
    t = time.monotonic()
    err, plan = None, None
    try:
        plan = planner.plan(cmd, ctx)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:80]}"
    dt = time.monotonic() - t
    tools_ = ([s.tool for s in plan.steps] + (["undo"] if plan.undo_last else [])) if plan else []
    gen = sum(x["gen_tokens"] for x in planner.trace)
    gen_s = sum(max(1e-9, x["total_s"] - x["prefill_s"]) for x in planner.trace)
    return {"s": dt, "err": err, "tools": tools_, "reply": (plan.reply if plan and isinstance(plan.reply, str) else ""),
            "trace": list(planner.trace), "rounds": len(planner.trace), "gen_tps": gen / gen_s if gen else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("DEMO_LLM_MODEL") or L.DEFAULT_MODEL_PATH)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("DEMO_LLM_THREADS") or 0) or None)
    ap.add_argument("--budget", type=float, default=L.TIMEOUT_S, help="the server's per-request budget (report only)")
    ap.add_argument("--lookups", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="run even if MemAvailable looks too low")
    ap.add_argument("--no-timeout-check", action="store_true")
    a = ap.parse_args()
    if not os.path.isfile(a.model):
        sys.exit(f"no model at {a.model} (image built without --build-arg WITH_LLM=1?)")
    threads = a.threads or min(4, L._cpus())
    env_report(a.model, threads)
    avail = mem().get("MemAvailable")
    need = os.path.getsize(a.model) / 2**20 + 700
    if avail is not None and avail < need and not a.force:
        sys.exit(f"MemAvailable {avail:.0f} MB < {need:.0f} MB: is the server holding the model (DEMO_AGENT_LLM=1)? "
                 "Run with DEMO_AGENT_LLM=0, or pass --force.")

    print("\n== load")
    m0, c0, th0 = mem(), cpu_times(), throttle()
    planner = L.LlmPlanner(a.model, allowed=DEMO_ALLOWED, timeout_s=600, n_threads=threads, max_lookups=a.lookups,
                           min_free_mb=0 if a.force else 600, log=lambda s: print("  " + s))
    t = time.monotonic()
    planner.start(background=False)
    if not planner.ready:
        sys.exit(f"model failed to load: {planner.error}")
    m1 = mem()
    be = planner._backend
    print(f"load {planner.load_s:.1f}s, system prefix {be.last.prompt_tokens} tokens evaluated in {planner.warm_s:.1f}s "
          f"({be.last.prompt_tokens / max(planner.warm_s, 1e-9):.1f} tok/s), total {time.monotonic() - t:.1f}s")
    for k in ("VmRSS", "RssAnon", "RssFile", "VmHWM", "MemAvailable"):
        if k in m1:
            print(f"  {k:13s} {m1[k]:7.0f} MB" + (f"  (was {m0[k]:.0f})" if k in m0 else ""))

    print(f"\n== {len(COMMANDS)} commands, each twice (budget {a.budget:g}s; p=prompt tokens, c=cached, g=generated)")
    rows = []
    for cmd, want, shown in COMMANDS:
        first = run_one(planner, cmd, shown)
        warm = run_one(planner, cmd, shown)
        ok = first["err"] is None
        # the expected tool, and no changes at all when the request only asks to look
        match = want in first["tools"] and (want in M.tools.MUTATING or not any(t in M.tools.MUTATING for t in first["tools"]))
        rows.append((cmd, first, warm, ok, match))
        flag = "ok " if ok and match else ("ok?" if ok else "BAD")
        print(f"[{flag}] {cmd!r}")
        print(f"      first {first['s']:5.1f}s{'  OVER BUDGET' if first['s'] > a.budget else ''}   "
              f"warm {warm['s']:5.1f}s   rounds {first['rounds']}   gen {first['gen_tps']:.1f} tok/s")
        print(f"      plan: {first['err'] or ' -> '.join(first['tools']) or '(reply only)'}"
              + (f"   (expected {want})" if ok and not match else ""))
        if first["reply"]:
            print(f"      reply: {first['reply'][:100]}")
        print(f"      first: {fmt_trace(first['trace'])}")
        print(f"      warm:  {fmt_trace(warm['trace'])}")

    c1, th1, m2 = cpu_times(), throttle(), mem()
    print("\n== summary")
    firsts, warms = [r[1]["s"] for r in rows], [r[2]["s"] for r in rows]
    print(f"valid plans: {sum(r[3] for r in rows)}/{len(rows)}   expected tool: {sum(r[4] for r in rows)}/{len(rows)}   "
          f"within {a.budget:g}s: {sum(s <= a.budget for s in firsts)}/{len(rows)}")
    print(f"first call: median {statistics.median(firsts):.1f}s, max {max(firsts):.1f}s   "
          f"warm: median {statistics.median(warms):.1f}s, max {max(warms):.1f}s")
    if "VmHWM" in m2:
        print(f"peak RSS {m2['VmHWM']:.0f} MB" + (f", MemAvailable now {m2['MemAvailable']:.0f} MB" if "MemAvailable" in m2 else ""))
    if c0 and c1 and c1[0] > c0[0]:
        print(f"CPU steal during the run: {100 * (c1[1] - c0[1]) / (c1[0] - c0[0]):.1f}% "
              "(time the host gave our shared vCPUs to others; high = throttled)")
    if th0 and th1:
        print("cgroup throttling:", {k: th1[k] - th0.get(k, 0) for k in th1})

    if not a.no_timeout_check:
        budget = max(0.1, min(2.0, 0.3 * statistics.median(firsts)))  # short enough that it must cut a plan off
        print(f"\n== deadline check (budget {budget:.2f}s): must give up on time, model still usable after")
        planner.timeout_s = budget
        r = run_one(planner, "make an album of the photos from the beach at sunset with the dog and call it Best", False)
        late = r["s"] - budget
        print(f"  {'gave up' if r['err'] else 'finished'} after {r['s']:.2f}s ({late:+.2f}s vs budget): "
              f"{r['err'] or 'no timeout (unexpected)'}")
        planner.timeout_s = 600
        time.sleep(0.5)
        r = run_one(planner, "show my albums", False)
        print(f"  next request: {r['s']:.1f}s, {r['err'] or ' -> '.join(r['tools'])}")


if __name__ == "__main__":
    main()
