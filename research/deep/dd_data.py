"""Data for the drawdown work: every trading-hour signal from 1.0x the threshold, Jun 1 - Dec 3 (walk-forward scores of both models, thresholds from earlier
months), simulated on the real Polymarket tape exactly as strong_opt.py, with BOTH T-43 checks (agree / agree strongly), the fill time, the dollars left after
the queue, and what was known at the decision (T-120 inputs) and at T-43 (the T-45 score).   python research/deep/dd_data.py -> /home/user/data/deep/dd_trades.parquet"""
import os, json, pickle, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
DEEP = "/home/user/data/deep/"; t0 = pd.Timestamp("2026-06-01").timestamp(); t1 = pd.Timestamp("2026-12-04").timestamp()
def wf(f):
    d = pd.read_parquet(DEEP + f).set_index("T"); th = pd.Series(np.nan, index=d.index)
    for m in sorted(d.ym.unique())[1:]: th[d.ym == m] = d.lgb_reg300[d.ym < m].abs().quantile(0.70)
    return d.lgb_reg300, th
s120, th120 = wf("ourcase_BTC_d-120_ph3.parquet"); s45, th45 = wf("ourcase_BTC_ph5.parquet")
W = [int(w) for w in s120.index if t0 <= w < t1 and np.isfinite(th120[w]) and abs(s120[w]) >= th120[w] and (pd.Timestamp(w, unit="s").dayofweek >= 5 or pd.Timestamp(w, unit="s").hour >= 16)]
CACHE = DEEP + "strong_opt_tapes.pkl"; TP = pickle.load(open(CACHE, "rb")); S = requests.Session()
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
need = [w for w in W if w not in TP or TP[w][0] is None]; print(f"{len(W)} signal windows (1.0x+), {len(need)} tapes to fetch", flush=True)
for i in range(0, len(need), 600):
    with ThreadPoolExecutor(8) as ex: TP.update(dict(ex.map(fetch, need[i:i + 600])))
    pickle.dump(TP, open(CACHE, "wb")); print(f"  fetched {min(i + 600, len(need))}/{len(need)}", flush=True)
FE = pd.read_parquet(DEEP + "feats_BTC_d-120_ph0_2025-01-12_2026-12-03.parquet", columns=["T", "x_twap", "lrv_300", "lrv_3600", "lrv_86400", "reg_rv_1d_7d", "reg_trend_4h", "reg_trend_1d", "r_900", "r_3600", "lcnt_300", "lvol_300", "lvol_ratio", "seas_now", "mtf_1h", "mtf_4h"]).set_index("T")
def sim(w, strong):
    up, pr = TP.get(w, (None, []))
    if up is None or not pr: return None
    sv = s120[w]; a = s45.get(w, np.nan); sd = 0 if sv > 0 else 1; ag = (not np.isfinite(a)) or ((a > 0) == (sv > 0) and (abs(a) >= th45.get(w, np.inf) if strong else True)); stop = -15 if ag else -44
    rel = np.array([p[0] for p in pr]); o0 = np.array([p[2] == 0 for p in pr], bool); buy = np.array([p[1] == "BUY" for p in pr], bool); px = np.array([p[3] for p in pr]); usd = px * np.array([p[4] for p in pr]); pu = np.where(o0, px, 1 - px); lu = (o0 & buy) | (~o0 & ~buy)
    po = pu if sd == 0 else 1 - pu; tb = lu if sd == 0 else ~lu; last = np.flatnonzero((rel < -118) & (rel >= -178)); pre = (rel < -118) & (rel >= -300)
    info = dict(up=up, pre_px=float(po[pre][-1]) if pre.any() else np.nan, pre_usd=float(usd[pre].sum()))
    if len(last) and ((tb[last[-1]] and po[last[-1]] <= 0.50 + 1e-6) or (not tb[last[-1]] and po[last[-1]] < 0.495)): return dict(info, st="refused")
    k = np.flatnonzero(~tb & (rel >= -118) & (rel <= stop) & (po <= 0.50 + 1e-6))
    if not len(k): return dict(info, st="unfilled")
    c = np.cumsum(usd[k]); okq = (po[k] < 0.495) | (c >= 50.0)
    if not okq.any(): return dict(info, st="unfilled")
    j = int(np.argmax(okq)); va = float(max(c[-1] - 50.0, 0.0)) if c[j] >= 50.0 else float(usd[k[j:]].sum()); return dict(info, st="filled", ft=float(rel[k[j]]), va=va)
rows = []
for w in W:
    a = sim(w, False); b = sim(w, True)
    if a is None: continue
    sv = s120[w]; x45 = s45.get(w, np.nan); r = dict(T=w, m=abs(sv) / th120[w], side=int(sv < 0), won=bool(a["up"]) if sv > 0 else not a["up"], m45=(np.sign(x45) * np.sign(sv) * abs(x45) / th45.get(w, np.nan)) if np.isfinite(x45) else np.nan,
                     pre_px=a["pre_px"], pre_usd=a["pre_usd"], st_agree=a["st"], ft_agree=a.get("ft", np.nan), va_agree=a.get("va", 0.0), st_strong=b["st"], ft_strong=b.get("ft", np.nan), va_strong=b.get("va", 0.0))
    if w in FE.index: r.update(FE.loc[w].to_dict())
    rows.append(r)
D = pd.DataFrame(rows); D.to_parquet(DEEP + "dd_trades.parquet", index=False)
print(f"wrote {len(D)} signals; filled with the agree check {int((D.st_agree == 'filled').sum())}, with the strong check {int((D.st_strong == 'filled').sum())}; m45 = T-45 score in our direction / its threshold (negative = disagrees)")
