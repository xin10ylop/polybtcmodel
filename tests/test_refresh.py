"""Unit checks of the autonomous refresh plumbing (no training): which model pair the bot loads, month spans of the history files,
and which processes a restart would signal.   python tests/test_refresh.py"""
import os, sys, json, shutil, tempfile, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); ok = 0; n = 0
tmp = tempfile.mkdtemp(); os.environ["NEWA_MODELS_LIVE"] = os.path.join(tmp, "live"); os.environ["REFRESH_DIR"] = os.path.join(tmp, "train"); os.environ["PAPER_DIR"] = os.path.join(tmp, "paper")
sys.path[:0] = [os.path.join(REPO, "polybtc"), os.path.join(REPO, "scripts")]
import newa_live; import monthly_refresh as MR


def check(name, cond):
    global ok, n; n += 1; ok += bool(cond); print(("PASS " if cond else "FAIL ") + name)


def pair(d, m120, m45, ready=True):
    os.makedirs(d, exist_ok=True)
    for dec, m in ((-120, m120), (-45, m45)):
        for ext in ("txt", "json"): shutil.copy(os.path.join(newa_live.MODELS, f"ourcase_BTC_d{dec}_live.{ext}"), d)
        j = os.path.join(d, f"ourcase_BTC_d{dec}_live.json"); meta = json.load(open(j)); meta["month"] = m; json.dump(meta, open(j, "w"))
    if ready: open(os.path.join(d, "READY"), "w").write("x\n")


repo_m = newa_live.pair_month(newa_live.MODELS); live = newa_live.MODELS_LIVE
newa_live.model_dir.cache_clear(); check("no refreshed folder: repo models", newa_live.model_dir() == newa_live.MODELS)
pair(os.path.join(live, "2099-01"), "2099-01", "2099-01", ready=False); newa_live.model_dir.cache_clear(); check("folder without READY ignored", newa_live.model_dir() == newa_live.MODELS)
pair(os.path.join(live, "2099-02"), "2099-02", "2099-01"); newa_live.model_dir.cache_clear(); check("pair with two different months ignored", newa_live.model_dir() == newa_live.MODELS)
pair(os.path.join(live, "2000-01"), "2000-01", "2000-01"); newa_live.model_dir.cache_clear(); check("older refreshed pair loses to newer repo models", newa_live.model_dir() == newa_live.MODELS)
pair(os.path.join(live, "2099-03"), "2099-03", "2099-03"); newa_live.model_dir.cache_clear(); check("newer READY pair wins", newa_live.model_dir() == os.path.join(live, "2099-03"))
a = newa_live.NewA(tier="top30"); check("NewA loads from the chosen folder", a.meta["month"] == "2099-03")
pair(os.path.join(live, "2099-04.FAILED"), "2099-04", "2099-04", ready=False); newa_live.model_dir.cache_clear(); check("FAILED folder ignored", newa_live.model_dir().endswith("2099-03"))
newa_live.model_dir.cache_clear()
check("first history month starts 2025-01-12", os.path.basename(MR.feat_name(-120, 0, "2025-01")) == "feats_BTC_d-120_ph0_2025-01-12_2025-01-31.parquet")
check("T-45 file name", os.path.basename(MR.feat_name(-45, 60, "2026-02")) == "feats_BTC_ph60_2026-02-01_2026-02-28.parquet")
check("month list", MR.months("2026-11", "2027-02") == ["2026-11", "2026-12", "2027-01", "2027-02"] and MR.prev("2027-01") == "2026-12")
# restart targets: only python processes running polybtc/paper_trader.py (not the bash loop around it, not --summary)
real = MR.subprocess.run
class R:
    stdout = "\n".join(["  101  5000 bash -c while true; do /home/user/venv/bin/python3 -W ignore polybtc/paper_trader.py >> x; done",
                        "  102   300 /home/user/venv/bin/python3 -W ignore polybtc/paper_trader.py", "  103    20 /home/user/venv/bin/python3 polybtc/paper_trader.py --summary",
                        "  104    20 /usr/bin/python3 other.py", "  105    20 grep polybtc/paper_trader.py"])
MR.subprocess.run = lambda *a, **k: R(); pids = MR.trader_pids(); MR.subprocess.run = real
check(f"restart signals only the python trader ({pids})", pids == [(102, 300)])
shutil.rmtree(tmp); print(f"{ok}/{n} passed"); sys.exit(0 if ok == n else 1)
