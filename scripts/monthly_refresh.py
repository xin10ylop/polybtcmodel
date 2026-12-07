"""Autonomous monthly refresh of the two live models, on the trading box (cron: scripts/install_refresh_cron.sh).  Needs nothing but the public
Binance archive: the box builds and keeps its own training history.

Exactly the validated research procedure (research/deep/wf_rebuild.py, scripts/train_month_model.py): at the start of month M the model is retrained
on every window since 2025-01-12 that ended at least a day before M (all grid phases), and its trade threshold is the top-30 % quantile of the
walk-forward out-of-sample (OOS) scores of all earlier months since 2025-10.  Each run does whatever is still missing, in order:

 1. history    for every finished month: Binance archive days (month - 12 days .. first day of the next month, perp required), a short timeline,
               scripts/dump_feats.py for both decisions and all grid phases -> $REFRESH_DIR/deep (one file per decision / phase / month).
               The first run builds 2025-01 .. last month (~700 archive days, a few hours, resumable); later runs add one month.
 2. OOS        each finished month since 2025-10: its phase-0 windows scored by that month's walk-forward model (the saved model that traded it, or,
               for months before this script ran, the same model retrained now) -> the two OOS files
 3. train      both models of month M into $NEWA_MODELS_LIVE/M.tmp (memory-lean, nice'd, 2 threads)
 4. checks     same features as now, data complete, more rows than before, thresholds within 0.7x-1.4x of the current ones, scores on last month
               correlate >= 0.8 with the current model's and 15-50 % of them clear the new threshold.  Any failure: the folder is left as
               M.FAILED and the bot keeps its model.
 5. publish    rename to $NEWA_MODELS_LIVE/M + READY; polybtc/newa_live.py loads the newest READY pair (or the repo's, if newer) at start-up
 6. restart    when the running trader started before the newest READY: SIGTERM the python trader (its handler cancels orders) and the
               setup_box.sh loop restarts it 5 s later with the same settings.
All heavy work and the restart happen only on weekdays 00:00-15:00 UTC (outside trading hours, REFRESH_HOURS); outside that slot a run pauses and
the next run resumes.  Log: $PAPER_DIR/refresh.log.
Manual:  python scripts/monthly_refresh.py [--month YYYY-MM] [--force] [--no-restart] [--any-time]"""
import os, sys, time, json, glob, shutil, fcntl, signal, argparse, subprocess, datetime as dt
REFRESH = os.environ.get("REFRESH_DIR", "/home/user/data_train"); DAYS = os.path.join(REFRESH, "days"); DEEP = os.path.join(REFRESH, "deep")
os.environ["BTC_DATA_DIR"] = REFRESH; os.environ["HIST_DATA_DIR"] = REFRESH                       # btcmodel / score_m2 read their data root at import
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "polybtc"), "/home/user/btcmovement2"]
import numpy as np, pandas as pd
import newa_live, train_month_model as TM
PAPER = os.environ.get("PAPER_DIR", "/home/user/paper"); LIVE = newa_live.MODELS_LIVE; PY = sys.executable
HIST_START = "2025-01-12"; TL_START = "2025-01-01"; OOS_START = "2025-10"                        # as the research files
QUIET = tuple(int(x) for x in os.environ.get("REFRESH_HOURS", "0-15").split("-"))              # weekday UTC hours for heavy work and restarts
THREADS = int(os.environ.get("TRAIN_THREADS", "2")); MIN_MEM_GB = float(os.environ.get("REFRESH_MIN_MEM_GB", "1.6"))
COMBOS = [(dec, p) for dec, phases, _ in TM.SPECS for p in phases]; ANY_TIME = False


class Pause(Exception): pass


def log(*a):
    s = f"{dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M:%S} " + " ".join(str(x) for x in a); print(s, flush=True)
    try: os.makedirs(PAPER, exist_ok=True); open(os.path.join(PAPER, "refresh.log"), "a").write(s + "\n")
    except OSError: pass


def quiet():
    now = dt.datetime.now(dt.UTC); return ANY_TIME or (now.weekday() < 5 and QUIET[0] <= now.hour < QUIET[1])


def check_slot():
    if not quiet(): raise Pause(f"outside the weekday {QUIET[0]:02d}-{QUIET[1]:02d} UTC slot")


def months(a, b):                                                       # 'YYYY-MM' strings a..b inclusive
    out = []; p = pd.Period(a, "M")
    while str(p) <= b: out.append(str(p)); p += 1
    return out


def prev(m): return str(pd.Period(m, "M") - 1)
def m0(m): return int(pd.Timestamp(m + "-01").timestamp())
def oos_path(dec): return os.path.join(DEEP, dict((d, f) for d, _, f in TM.SPECS)[dec] + ".parquet")
def span(m):                                                            # first and last day of month m in the history
    a = max(pd.Timestamp(m + "-01"), pd.Timestamp(HIST_START)); return a, pd.Timestamp(m + "-01") + pd.offsets.MonthEnd(0)
def feat_name(dec, p, m):
    a, b = span(m); return os.path.join(DEEP, f"feats_BTC_{'' if dec == -45 else f'd{dec}_'}ph{p}_{a:%Y-%m-%d}_{b:%Y-%m-%d}.parquet")


# ---------- 1. history of finished months
def ensure_days(d0, d1):
    from btcmodel import data as m2
    for d in pd.date_range(d0, d1):
        d = d.date(); f = os.path.join(DAYS, f"{d}.npz")
        if os.path.exists(f) and "p_close" in np.load(f).files: continue
        check_slot()
        try: m2.build_day(d, force=True)
        except Exception as e: raise RuntimeError(f"Binance archive {d} not available yet ({repr(e)[:100]})")
        if "p_close" not in np.load(f).files: os.remove(f); raise RuntimeError(f"Binance perp archive {d} not published yet")


def dump_month(m):
    if all(os.path.exists(feat_name(dec, p, m)) for dec, p in COMBOS): return False
    a, b = span(m); start = max(a - pd.Timedelta(days=12), pd.Timestamp(TL_START)).date(); end = (b + pd.Timedelta(days=1)).date()
    ensure_days(start, end); check_slot()
    from btcmodel.timeline import build_timeline
    build_timeline(start, end)
    env = dict(os.environ, DEEP_DIR=DEEP, BTC_DATA_DIR=REFRESH, HIST_DATA_DIR=REFRESH, ASSET="BTC", OMP_NUM_THREADS=str(THREADS))
    for dec, p in COMBOS:
        f = feat_name(dec, p, m)
        if os.path.exists(f): continue
        r = subprocess.run(["nice", "-n", "19", PY, "-W", "ignore", os.path.join(HERE, "dump_feats.py"), str(a.date()), str(b.date()), str(p), "31"],
                           env=dict(env, DEC=str(dec)), capture_output=True, text=True, cwd=REPO)
        if r.returncode or not os.path.exists(f): raise RuntimeError(f"dump_feats T{dec} ph{p} {m} failed: {(r.stderr or r.stdout)[-400:]}")
        D = pd.read_parquet(f, columns=["T", "x_twap"]); want = ((b - a).days + 1) * 288
        if len(D) != want or D.x_twap.isna().any() or D["T"].min() < int(a.timestamp()) or D["T"].max() >= int((b + pd.Timedelta(days=1)).timestamp()):
            os.remove(f); raise RuntimeError(f"features T{dec} ph{p} {m}: {len(D)} rows (want {want}) or missing labels")
    log(f"history: {m} done ({len(COMBOS)} feature files, {((b - a).days + 1) * 288} windows each)"); return True


# ---------- 2. out-of-sample scores of finished months
def feats_now():
    d = newa_live.model_dir(); return {dec: json.load(open(os.path.join(d, f"ourcase_BTC_d{dec}_live.json")))["features"] for dec, _, _ in TM.SPECS}


def model_for(m):
    """Folder of the walk-forward model of month m: the one that traded (repo models/ or a published month folder) or, if none, trained now."""
    for d in (newa_live.MODELS, os.path.join(LIVE, m)):
        if newa_live.pair_month(d) == m and (d == newa_live.MODELS or os.path.exists(os.path.join(d, "READY"))): return d
    d = os.path.join(REFRESH, "wf", m)
    if newa_live.pair_month(d) != m:
        check_slot(); F = feats_now(); tmp = d + ".tmp"
        for dec, phases, _ in TM.SPECS:
            b, meta = TM.train_one(DEEP, dec, phases, oos_path(dec), m, F=F[dec], threads=THREADS); TM.save(b, meta, tmp, dec)
        shutil.rmtree(d, ignore_errors=True); os.replace(tmp, d)
    return d


def month_rows(dec, m, F):
    """Phase-0 (real Polymarket) windows of month m."""
    a, b = m0(m), m0(str(pd.Period(m, "M") + 1)); cols = list(dict.fromkeys(["T", "y_twap", "x_twap"] + F))
    P = pd.concat([pd.read_parquet(f, columns=cols, filters=[("T", ">=", a), ("T", "<", b)]) for f in TM.feat_files(DEEP, dec, (0,))], ignore_index=True).sort_values("T")
    if len(P) != (b - a) // 300: raise RuntimeError(f"month {m} T{dec}: {len(P)} phase-0 windows, want {(b - a) // 300}")
    return P.reset_index(drop=True)


def score(d, dec, m):
    import lightgbm as lgb
    meta = json.load(open(os.path.join(d, f"ourcase_BTC_d{dec}_live.json"))); b = lgb.Booster(model_file=os.path.join(d, f"ourcase_BTC_d{dec}_live.txt"))
    P = month_rows(dec, m, meta["features"]); return P, b.predict(P[meta["features"]].values.astype(np.float32)), meta


def oos_months():
    if not os.path.exists(oos_path(-120)) or not os.path.exists(oos_path(-45)): return set()
    return set(pd.read_parquet(oos_path(-120), columns=["ym"]).ym) & set(pd.read_parquet(oos_path(-45), columns=["ym"]).ym)


def add_oos(m):
    d = model_for(m)
    for dec, _, _ in TM.SPECS:
        P, s, _ = score(d, dec, m)
        new = pd.DataFrame({"T": P["T"].values.astype(np.int64), "ym": m, "y_twap": P.y_twap.values.astype(np.int8), "x_twap": P.x_twap.values, "lgb_reg300": s})
        if os.path.exists(oos_path(dec)): o = pd.read_parquet(oos_path(dec)); new = pd.concat([o[o.ym != m], new.astype({"ym": o.ym.dtype})], ignore_index=True)
        new.sort_values("T").to_parquet(oos_path(dec) + ".tmp", index=False); os.replace(oos_path(dec) + ".tmp", oos_path(dec))
    log(f"OOS: {m} scored by its own walk-forward model ({d})")


# ---------- 3-5. train, check, publish
def train_and_publish(M):
    check_slot(); cur = newa_live.model_dir(); P = prev(M); tmp = os.path.join(LIVE, M + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); F = feats_now(); report = {}
    for dec, phases, _ in TM.SPECS:
        t = time.time(); b, meta = TM.train_one(DEEP, dec, phases, oos_path(dec), M, F=F[dec], threads=THREADS); TM.save(b, meta, tmp, dec)
        old = json.load(open(os.path.join(cur, f"ourcase_BTC_d{dec}_live.json")))
        Pf, s_old, _ = score(cur, dec, P); s_new = b.predict(Pf[meta["features"]].values.astype(np.float32)); thr = meta["tier_abs_score"]["top30"]
        r = dict(seconds=round(time.time() - t), rows=meta["rows"], rows_before=old["rows"], trained_through=meta["trained_through"], top30=thr, top30_before=old["tier_abs_score"]["top30"],
                 corr_last_month=float(np.corrcoef(s_new, s_old)[0, 1]), share_over_thr_last_month=float(np.mean(np.abs(s_new) >= thr)))
        fails = [k for k, ok in [("features", meta["features"] == old["features"]), ("finite", bool(np.isfinite(s_new).all()) and np.isfinite(thr)),
                                  ("complete", pd.Timestamp(meta["trained_through"]) >= pd.Timestamp(M + "-01") - pd.Timedelta(days=3)), ("rows", meta["rows"] > old["rows"]),
                                  ("threshold", 0.7 <= thr / r["top30_before"] <= 1.4), ("corr", r["corr_last_month"] >= 0.8), ("share", 0.15 <= r["share_over_thr_last_month"] <= 0.5)] if not ok]
        r["failed"] = fails; report[f"T{dec}"] = r; log(f"train T{dec} {M}: {json.dumps(r)}")
    json.dump(dict(report, month=M, built=f"{dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M:%S}", previous=cur), open(os.path.join(tmp, "checks.json"), "w"), indent=1)
    if any(r["failed"] for r in report.values()):
        bad = os.path.join(LIVE, M + ".FAILED"); shutil.rmtree(bad, ignore_errors=True); os.replace(tmp, bad)
        raise RuntimeError(f"checks FAILED for {M}: { {k: r['failed'] for k, r in report.items()} } - keeping {cur}; see {bad}/checks.json")
    dst = os.path.join(LIVE, M); shutil.rmtree(dst, ignore_errors=True); os.replace(tmp, dst); open(os.path.join(dst, "READY"), "w").write(f"{dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M:%S}\n")
    newa_live.model_dir.cache_clear(); log(f"published {dst} (thresholds T-120 {report['T-120']['top30']:.4f}, T-45 {report['T-45']['top30']:.4f})")


# ---------- 6. restart the trader when it runs an older model
def trader_pids():
    out = subprocess.run(["ps", "-eo", "pid=,etimes=,args="], capture_output=True, text=True).stdout.splitlines(); r = []
    for l in out:
        p = l.split(None, 2)
        if len(p) == 3 and os.path.basename(p[2].split()[0]).startswith("python") and "polybtc/paper_trader.py" in p[2] and "--summary" not in p[2]: r.append((int(p[0]), int(p[1])))
    return r


def maybe_restart():
    d = newa_live.model_dir(); ready = os.path.join(d, "READY")
    if not os.path.exists(ready): return                                    # repo models: a deploy restarts the bot itself
    stale = [pid for pid, age in trader_pids() if time.time() - age < os.path.getmtime(ready)]
    if not stale: return
    if not quiet(): log(f"restart pending: trader {stale} runs an older model; waiting for a weekday {QUIET[0]:02d}-{QUIET[1]:02d} UTC slot"); return
    for pid in stale: os.kill(pid, signal.SIGTERM)
    log(f"restart: SIGTERM to trader {stale} to load {d}")
    for _ in range(60):
        time.sleep(3); new = [pid for pid, age in trader_pids() if pid not in stale]
        if new: break
    else: log("restart: WARNING no trader came back within 3 minutes (no restart loop running?)"); return
    time.sleep(40); pl = os.path.join(PAPER, "paper.log"); tail = open(pl, errors="replace").read()[-20000:] if os.path.exists(pl) else ""
    m = newa_live.pair_month(d); log(f"restart: trader {new} running" + (f", start-up line shows model month {m}" if f"model month {m}" in tail else ", start-up line not seen yet (check paper.log)"))


def main():
    global ANY_TIME
    ap = argparse.ArgumentParser(); ap.add_argument("--month"); ap.add_argument("--force", action="store_true"); ap.add_argument("--no-restart", action="store_true"); ap.add_argument("--any-time", action="store_true")
    a = ap.parse_args(); ANY_TIME = a.any_time; os.makedirs(DAYS, exist_ok=True); os.makedirs(DEEP, exist_ok=True); lock = open(os.path.join(REFRESH, ".lock"), "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("another refresh is running"); return 0
    M = a.month or f"{dt.datetime.now(dt.UTC):%Y-%m}"; cur = newa_live.pair_month(newa_live.model_dir()); last = prev(M)
    try:
        need_hist = [m for m in months(HIST_START[:7], last) if not all(os.path.exists(feat_name(dec, p, m)) for dec, p in COMBOS)]
        need_oos = [m for m in months(OOS_START, last) if m not in oos_months()]
        if need_hist or need_oos or cur < M or a.force:
            check_slot(); mem = int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6
            if mem < MIN_MEM_GB: raise RuntimeError(f"only {mem:.1f} GB memory available (need {MIN_MEM_GB})")
            os.nice(10); log(f"refresh: live model month {cur or '?'}, target {M}; history to build: {len(need_hist)} months, OOS to score: {len(need_oos)} months")
            for m in need_hist: dump_month(m)
            for m in need_oos: add_oos(m)
            if cur < M or a.force: train_and_publish(M)
            keep = sorted(glob.glob(os.path.join(DAYS, "*.npz")))[:-70]
            for f in keep: os.remove(f)                                    # the archive days are only needed while their month is built
        if not a.no_restart: maybe_restart()
    except Pause as e:
        log(f"refresh paused ({e}); resumes at the next run"); return 0
    except Exception as e:
        log(f"refresh FAILED (the bot keeps model month {cur or '?'}; retried at the next run): {repr(e)[:600]}"); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
