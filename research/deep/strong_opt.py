"""Tuning the strong-signal rule's three numbers on the real Polymarket tape: the cut-off (trade from m x the threshold), where the stake doubles (d x),
and by how much (x1.5 / x2 / x3).  Walk-forward scores of both models (wf_rebuild.py), thresholds from earlier months only, trading hours, bid 0.50 from T-118
(refused when our side was last seen on offer at <= 0.50), filled once somebody sells below 0.50 or $50 has been sold at 0.50, cancelled at T-44 unless
the T-45 model agrees AND is in its own top 30 %, else at T-15; results from Polymarket.  Chosen on Jun 1 - Sep 30, judged on Oct 1 - Dec 3.
  python research/deep/strong_opt.py"""
import os, json, pickle, itertools, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
DEEP = "/home/user/data/deep/"; t0 = pd.Timestamp("2026-06-01").timestamp(); t1 = pd.Timestamp("2026-12-04").timestamp(); CUT = pd.Timestamp("2026-10-01").timestamp()
def wf(f):
    d = pd.read_parquet(DEEP + f).set_index("T"); th = pd.Series(np.nan, index=d.index)
    for m in sorted(d.ym.unique())[1:]: th[d.ym == m] = d.lgb_reg300[d.ym < m].abs().quantile(0.70)
    return d.lgb_reg300, th
s120, th120 = wf("ourcase_BTC_d-120_ph3.parquet"); s45, th45 = wf("ourcase_BTC_ph5.parquet")
W = [int(w) for w in s120.index if t0 <= w < t1 and np.isfinite(th120[w]) and abs(s120[w]) >= 1.4 * th120[w] and (pd.Timestamp(w, unit="s").dayofweek >= 5 or pd.Timestamp(w, unit="s").hour >= 16)]
CACHE = DEEP + "strong_opt_tapes.pkl"; TP = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
if os.path.exists(DEEP + "strong_lab_tapes.pkl"): TP.update({k: v for k, v in pickle.load(open(DEEP + "strong_lab_tapes.pkl", "rb")).items() if k not in TP})
S = requests.Session()
def fetch(w):
    for k in range(5):
        try:
            m = S.get("https://gamma-api.polymarket.com/events", params=dict(slug=f"btc-updown-5m-{w}"), timeout=20).json()[0]["markets"][0]; p = json.loads(m.get("outcomePrices") or "[]"); up = (float(p[0]) > 0.5) if p and (float(p[0]) > 0.99 or float(p[0]) < 0.01) else None; pr = []; cur = None
            while True:
                d = S.get("https://data-api.polymarket.com/v2/trades", params=dict(condition=m["conditionId"], limit=1000, **({"cursor": cur} if cur else {})), timeout=30).json(); pr += [(int(r["timestamp"]) - w, r["side"], int(r["outcome_index"]), float(r["price"]), float(r["size"])) for r in d.get("data") or [] if -200 <= int(r["timestamp"]) - w <= 0]; pg = d.get("pagination") or {}; cur = pg.get("next_cursor")
                if not pg.get("has_more") or not cur: break
            return w, (up, sorted(pr))
        except Exception: pass
    return w, (None, [])
need = [w for w in W if w not in TP or TP[w][0] is None]; print(f"{len(W)} signal windows (1.4x+, trading hours), {len(need)} tapes to fetch", flush=True)
for i in range(0, len(need), 600):
    with ThreadPoolExecutor(8) as ex: TP.update(dict(ex.map(fetch, need[i:i + 600])))
    pickle.dump(TP, open(CACHE, "wb")); print(f"  fetched {min(i + 600, len(need))}/{len(need)}", flush=True)
rows = []
for w in W:
    up, pr = TP.get(w, (None, []))
    if up is None or not pr: continue
    sv = s120[w]; a = s45.get(w, np.nan); sd = 0 if sv > 0 else 1; keep = (not np.isfinite(a)) or ((a > 0) == (sv > 0) and abs(a) >= th45.get(w, np.inf)); stop = -15 if keep else -44
    rel = np.array([p[0] for p in pr]); o0 = np.array([p[2] == 0 for p in pr], bool); buy = np.array([p[1] == "BUY" for p in pr], bool); px = np.array([p[3] for p in pr]); usd = px * np.array([p[4] for p in pr]); pu = np.where(o0, px, 1 - px); lu = (o0 & buy) | (~o0 & ~buy)
    po = pu if sd == 0 else 1 - pu; tb = lu if sd == 0 else ~lu; last = np.flatnonzero((rel < -118) & (rel >= -178))
    if len(last) and ((tb[last[-1]] and po[last[-1]] <= 0.50 + 1e-6) or (not tb[last[-1]] and po[last[-1]] < 0.495)): continue
    k = np.flatnonzero(~tb & (rel >= -118) & (rel <= stop) & (po <= 0.50 + 1e-6))
    if not len(k): continue
    c = np.cumsum(usd[k]); okq = (po[k] < 0.495) | (c >= 50.0)
    if not okq.any(): continue
    j = int(np.argmax(okq)); va = float(max(c[-1] - 50.0, 0.0)) if c[j] >= 50.0 else float(usd[k[j:]].sum())
    rows.append(dict(T=w, m=abs(sv) / th120[w], won=(up if sd == 0 else not up), va=va))
F = pd.DataFrame(rows).sort_values("T").reset_index(drop=True); F["day"] = pd.to_datetime(F["T"], unit="s").dt.strftime("%Y-%m-%d"); F["wk"] = pd.to_datetime(F["T"], unit="s").dt.to_period("W"); F["sel"] = F["T"] < CUT
F.to_parquet(DEEP + "strong_opt_fills.parquet", index=False); print(f"fills: {len(F)} ({int(F.sel.sum())} in Jun-Sep, {int((~F.sel).sum())} in Oct-Dec 3)\n")
ND_S = len(pd.date_range("2026-06-01", "2026-09-30")); ND_C = len(pd.date_range("2026-10-01", "2026-12-03"))
def dd(x): c = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max()) if len(c) else 0.0
def ev(g, base, dcut, mult, liq):
    st = base * np.where(g.m.values >= dcut, mult, 1.0); s_ = np.minimum(st, g.va.values) if liq else st; p = np.where(g.won.values, 1.0, -1.0) * s_ + s_ * 0.007; wp = pd.Series(p).groupby(g.wk.values).sum()
    return p.sum(), dd(p), int((wp < 0).sum()), len(wp)
R = []
for mmin, dcut, mult in itertools.product((1.4, 1.5, 1.6, 1.7, 1.8), (99, 1.8, 2.0, 2.2, 2.5, 3.0), (1.5, 2.0, 3.0)):
    if dcut == 99 and mult != 2.0: continue
    if dcut != 99 and dcut <= mmin: continue
    g = F[F.m >= mmin]; e = g[g.sel]; c = g[~g.sel]; r = {"cut-off": mmin, "doubles from": "never" if dcut == 99 else dcut, "x": 1 if dcut == 99 else mult}
    for nm, h, nd in (("SEL", e, ND_S), ("CONF", c, ND_C)):
        pt, dv, lw, nw = ev(h, 10, dcut, mult, False); r.update({f"{nm} trades/day": round(len(h) / nd, 1), f"{nm} win %": round(100 * h.won.mean(), 1), f"{nm} $10": round(pt), f"{nm} DD": round(dv), f"{nm} profit/DD": round(pt / max(dv, 1), 1), f"{nm} losing wks": f"{lw}/{nw}"})
    pa, da, _, _ = ev(g, 100, dcut, mult, True); r["$100 base (fill-limited), whole period"] = round(pa); r["$100 DD"] = round(da); R.append(r)
R = pd.DataFrame(R); pd.set_option("display.width", 320); pd.set_option("display.max_rows", 200)
print("ALL VERSIONS (SEL = Jun 1 - Sep 30, chooses; CONF = Oct 1 - Dec 3, judges):"); print(R.to_string(index=False)); R.to_csv(DEEP + "strong_opt_grid.csv", index=False)
best = R.sort_values("SEL profit/DD", ascending=False).head(8); print("\nBEST 8 BY PROFIT PER DOLLAR OF DRAWDOWN ON JUN-SEP, and how they did after:"); print(best[["cut-off", "doubles from", "x", "SEL $10", "SEL profit/DD", "CONF win %", "CONF $10", "CONF DD", "CONF profit/DD", "$100 base (fill-limited), whole period", "$100 DD"]].to_string(index=False))
cur = R[(R["cut-off"] == 1.6) & (R["doubles from"] == 2.2) & (R.x == 2.0)]; print("\nTHE DEPLOYED VERSION (1.6x, doubles at 2.2x):"); print(cur[["SEL $10", "SEL profit/DD", "CONF win %", "CONF $10", "CONF DD", "CONF profit/DD", "$100 base (fill-limited), whole period", "$100 DD"]].to_string(index=False))
