"""Final audit of the drawdown change (edge sizing, $8 at 1.6x) against the rule it replaces (1.6x rule: $10 from 1.6x the threshold, $20 from 2.2x),
both with the strong T-45 check, trading hours only (weekends + weekday 16-24 UTC), 5-share minimum, maker rebate 0.7 %.
  RESEARCH  Jun 1 - Nov 10 21:00: walk-forward models of each month, thresholds from earlier months (dd_trades.parquet, real Polymarket tape)
  LIVE      Nov 10 21:00 (first real trade) - Dec 6 24:00: the deployed December models, Binance official archive, real Polymarket tape + resolution
  python research/deep/audit_dd_final.py"""
import os, glob, json, pickle, numpy as np, pandas as pd, lightgbm as lgb, requests
from concurrent.futures import ThreadPoolExecutor
DEEP = "/home/user/data/deep/"; MOD = "/home/user/polybtcmodel/models/"; LIVE0 = pd.Timestamp("2026-11-10T21:00").timestamp(); LIVE1 = pd.Timestamp("2026-12-07").timestamp()
P = lambda m: 1 / (1 + np.exp(-(0.112 + 0.310 * np.log(m)))); mult = lambda m: (2 * P(m) - 1) / (2 * P(1.6) - 1); rng = np.random.default_rng(1)
hours = lambda w: pd.Timestamp(w, unit="s").dayofweek >= 5 or pd.Timestamp(w, unit="s").hour >= 16

# ---------------- live period: deployed models on the official archive, fills on the real tape
def prod(dec):
    F = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{DEEP}live_check_feats_d{dec}_*.parquet"))]).drop_duplicates("T", keep="last").set_index("T").sort_index(); meta = json.load(open(f"{MOD}ourcase_BTC_d{dec}_live.json"))
    return pd.Series(lgb.Booster(model_file=f"{MOD}ourcase_BTC_d{dec}_live.txt").predict(F[meta["features"]].values), index=F.index), meta["tier_abs_score"]["top30"]
S120, thr = prod(-120); S45, thr45 = prod(-45)
cov = S120.index[(S120.index >= LIVE0) & (S120.index < LIVE1)]; print(f"live inputs: {len(cov)} of {int((LIVE1 - LIVE0) // 300)} windows, {pd.Timestamp(cov.min(), unit='s')} .. {pd.Timestamp(cov.max(), unit='s')}")
idx = [int(w) for w in cov if abs(S120[w]) >= thr and hours(w)]
CACHE = DEEP + "strong_lab_tapes.pkl"; TP = pickle.load(open(CACHE, "rb")); TP.update({k: v for k, v in pickle.load(open(DEEP + "strong_opt_tapes.pkl", "rb")).items() if k not in TP})
def fetch(w):
    for _ in range(4):
        try:
            m = requests.get("https://gamma-api.polymarket.com/events", params=dict(slug=f"btc-updown-5m-{w}"), timeout=20).json()[0]["markets"][0]; p = json.loads(m.get("outcomePrices") or "[]")
            up = (float(p[0]) > 0.5) if p and (float(p[0]) > 0.99 or float(p[0]) < 0.01) else None; pr = []; cur = None
            while True:
                d = requests.get("https://data-api.polymarket.com/v2/trades", params=dict(condition=m["conditionId"], limit=1000, **({"cursor": cur} if cur else {})), timeout=30).json()
                pr += [(int(r["timestamp"]) - w, r["side"], int(r["outcome_index"]), float(r["price"]), float(r["size"])) for r in d.get("data") or [] if -200 <= int(r["timestamp"]) - w <= 0]
                pg = d.get("pagination") or {}; cur = pg.get("next_cursor")
                if not pg.get("has_more") or not cur: break
            return w, (up, sorted(pr))
        except Exception: pass
    return w, (None, [])
need = [w for w in idx if w not in TP or TP[w][0] is None]
if need:
    with ThreadPoolExecutor(6) as ex: TP.update(dict(ex.map(fetch, need)))
    pickle.dump(TP, open(CACHE, "wb"))
def sim(w):
    up, pr = TP.get(w, (None, []))
    if up is None or not pr: return None
    sv = S120[w]; a = S45.get(w, np.nan); sd = 0 if sv > 0 else 1; ag = (not np.isfinite(a)) or ((a > 0) == (sv > 0) and abs(a) >= thr45); stop = -15 if ag else -44
    rel = np.array([p[0] for p in pr]); o0 = np.array([p[2] == 0 for p in pr], bool); buy = np.array([p[1] == "BUY" for p in pr], bool); px = np.array([p[3] for p in pr]); usd = px * np.array([p[4] for p in pr])
    pu = np.where(o0, px, 1 - px); lu = (o0 & buy) | (~o0 & ~buy); po = pu if sd == 0 else 1 - pu; tb = lu if sd == 0 else ~lu; last = np.flatnonzero((rel < -118) & (rel >= -178)); won = up if sd == 0 else not up
    if len(last) and ((tb[last[-1]] and po[last[-1]] <= 0.50 + 1e-6) or (not tb[last[-1]] and po[last[-1]] < 0.495)): return ("refused", won, 0.0)
    k = np.flatnonzero(~tb & (rel >= -118) & (rel <= stop) & (po <= 0.50 + 1e-6))
    if not len(k): return ("unfilled", won, 0.0)
    c = np.cumsum(usd[k]); okq = (po[k] < 0.495) | (c >= 50.0)
    if not okq.any(): return ("unfilled", won, 0.0)
    j = int(np.argmax(okq)); return ("filled", won, float(max(c[-1] - 50.0, 0.0)) if c[j] >= 50.0 else float(usd[k[j:]].sum()))
rows = [dict(T=w, m=abs(S120[w]) / thr, st=r[0], won=r[1], va=r[2]) for w in idx for r in [sim(w)] if r is not None]
L = pd.DataFrame(rows); print(f"live signals {len(idx)}, with tape and resolution {len(L)}, filled {int((L.st == 'filled').sum())}")
L = L[L.st == "filled"]

# ---------------- research period
D = pd.read_parquet(DEEP + "dd_trades.parquet"); R = D[(D.st_strong == "filled") & (D["T"] < LIVE0)][["T", "m", "won", "va_strong"]].rename(columns={"va_strong": "va"})

def dd(x): c = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())
def stats(G, rule, t0, t1, cap=False):
    G = G[G.m >= 1.6] if rule == "1.6x" else G; G = G.sort_values("T")
    st = np.where(G.m.values >= 2.2, 20.0, 10.0) if rule == "1.6x" else 8 * mult(G.m.values)
    if cap: st = np.minimum(st, np.maximum(G.va.values, 2.5))
    sh = np.maximum(np.floor(st / 0.5 * 100) / 100, 5.0); st = sh * 0.5; pnl = np.where(G.won.values, 1.0, -1.0) * st + st * 0.007
    days = pd.date_range(pd.Timestamp(t0, unit="s").normalize(), pd.Timestamp(t1 - 1, unit="s").normalize()).strftime("%Y-%m-%d"); d = pd.to_datetime(G["T"].values, unit="s")
    dly = pd.Series(pnl).groupby(d.strftime("%Y-%m-%d")).sum().reindex(days, fill_value=0.0); wk = pd.Series(pnl).groupby(d.to_period("W")).sum()
    n = len(days); boots = [dd(dly.values[rng.integers(0, n, n)]) for _ in range(4000)]
    return dict(trades=len(G), per_day=len(G) / n, win=100 * G.won.mean(), avg_stake=st.mean(), profit=pnl.sum(), per_dayp=pnl.sum() / n, maxdd=dd(pnl), dd95=float(np.quantile(boots, .95)),
                worst_day=dly.min(), losing_days=int((dly < 0).sum()), days=n, losing_weeks=int((wk < 0).sum()), weeks=len(wk), ratio=pnl.sum() / max(dd(pnl), 1e-9)), dly
# live period, strictly out of sample: each month's walk-forward model (November model for Nov 10-30, December model for Dec 1-6; the December
# walk-forward model IS the deployed one).  dd_trades has the walk-forward scores through Dec 3; Dec 4-6 come from the replay above.
LO = pd.concat([D[(D.st_strong == "filled") & (D["T"] >= LIVE0)][["T", "m", "won", "va_strong"]].rename(columns={"va_strong": "va"}), L[L["T"] >= pd.Timestamp("2026-12-04").timestamp()][["T", "m", "won", "va"]]], ignore_index=True)
out = {}
for per, G, t0, t1 in (("RESEARCH Jun 1 - Nov 10", R, pd.Timestamp("2026-06-01").timestamp(), LIVE0), ("LIVE Nov 10 21:00 - Dec 6, out-of-sample models", LO, LIVE0, LIVE1), ("LIVE Nov 10 21:00 - Dec 6, December model throughout", L, LIVE0, LIVE1)):
    print(f"\n=== {per}")
    print(f"{'':32s}{'trades':>7s}{'/day':>6s}{'win %':>7s}{'avg $':>7s}{'profit':>9s}{'$/day':>7s}{'max DD':>8s}{'DD95':>7s}{'worst day':>10s}{'losing days':>12s}{'losing wks':>11s}{'profit/DD':>10s}")
    for rule, lbl in (("1.6x", "before: 1.6x rule ($10, $20 2.2x+)"), ("edge", "now: edge sizing ($8 at 1.6x)")):
        s, dly = stats(G, rule, t0, t1); out[(per, rule)] = (s, dly)
        print(f"{lbl:32s}{s['trades']:7d}{s['per_day']:6.1f}{s['win']:7.1f}{s['avg_stake']:7.2f}{s['profit']:+9.0f}{s['per_dayp']:+7.1f}{s['maxdd']:8.0f}{s['dd95']:7.0f}{s['worst_day']:+10.0f}{s['losing_days']:5d} of {s['days']:<4d}{s['losing_weeks']:4d} of {s['weeks']:<3d}{s['ratio']:10.1f}")
    a, b = out[(per, "1.6x")][1].values, out[(per, "edge")][1].values; n = len(a); pdf, r = [], []
    for _ in range(4000):
        i = rng.integers(0, n, n); pdf.append(b[i].sum() - a[i].sum()); r.append(dd(b[i]) / max(dd(a[i]), 1e-9))
    pdf, r = np.array(pdf), np.array(r)
    print(f"paired day-bootstrap: edge minus 1.6x profit median ${np.median(pdf):+.0f} (90 % ${np.quantile(pdf,.05):+.0f}..${np.quantile(pdf,.95):+.0f}, edge ahead in {100*(pdf>0).mean():.0f} %); "
          f"edge's max drawdown smaller in {100*(r<1).mean():.0f} % of runs, median ratio {np.median(r):.2f}")
    sc = stats(G, "edge", t0, t1, cap=True)[0]; sc1 = stats(G, "1.6x", t0, t1, cap=True)[0]
    print(f"with each stake capped at the dollars actually sold to us after the queue: 1.6x ${sc1['profit']:+.0f} (DD ${sc1['maxdd']:.0f}), edge ${sc['profit']:+.0f} (DD ${sc['maxdd']:.0f})")
for per, G in (("RESEARCH Jun 1 - Nov 10", R), ("LIVE out-of-sample", LO)):
    F16 = G[G.m >= 1.6]; W = G[G.m < 1.6]
    print(f"{per}: strong signals (1.6x+) {len(F16)} won {100*F16.won.mean():.1f} %; weaker signals (1.0-1.6x, only traded by edge sizing) {len(W)} won {100*W.won.mean():.1f} %")
x = out[("LIVE Nov 10 21:00 - Dec 6, out-of-sample models", "1.6x")][1]; y = out[("LIVE Nov 10 21:00 - Dec 6, out-of-sample models", "edge")][1]
wx = x.groupby(pd.to_datetime(x.index).to_period("W")).sum(); wy = y.groupby(pd.to_datetime(y.index).to_period("W")).sum()
print("\nlive, week by week (1.6x rule / edge sizing):", "  ".join(f"{k.start_time:%m-%d}: {wx[k]:+.0f}/{wy[k]:+.0f}" for k in wx.index))
print("live, day by day (1.6x rule / edge sizing):", "  ".join(f"{k[5:]}: {x[k]:+.0f}/{y[k]:+.0f}" for k in x.index))
