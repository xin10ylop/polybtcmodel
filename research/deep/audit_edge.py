"""Audit of edge sizing before deployment.
 1) AS DEPLOYED: Nov 10 21:00 - Dec 3 replayed with the LIVE models and the live threshold (0.0700), the strong T-45 check with the live T-45 threshold, the
    stakes the bot would place (5-share minimum), real Polymarket tape.  Edge sizing vs the 1.6x rule, by signal strength, and with m recalibrated.
 2) The fill model against the REAL fills of Nov 10-15 (wallet history), by signal strength: does the simulation fill the same windows and win the same?
 3) Paired day-bootstrap of the walk-forward comparison: how sure is the drawdown cut?
 4) Concurrency: the most orders/positions open at once (MAX_OPEN=6).
  python research/deep/audit_edge.py"""
import glob, json, pickle, numpy as np, pandas as pd, lightgbm as lgb, requests
DEEP = "/home/user/data/deep/"; MOD = "/home/user/polybtcmodel/models/"; t0 = pd.Timestamp("2026-11-10T21:00").timestamp(); t1 = pd.Timestamp("2026-12-04").timestamp(); rng = np.random.default_rng(1)
P = lambda m: 1 / (1 + np.exp(-(0.112 + 0.310 * np.log(m)))); mult = lambda m: (2 * P(m) - 1) / (2 * P(1.6) - 1)
def prod(dec):
    F = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{DEEP}live_check_feats_d{dec}_*.parquet"))]).drop_duplicates("T", keep="last").set_index("T").sort_index(); meta = json.load(open(f"{MOD}ourcase_BTC_d{dec}_live.json"))
    return pd.Series(lgb.Booster(model_file=f"{MOD}ourcase_BTC_d{dec}_live.txt").predict(F[meta["features"]].values), index=F.index), meta["tier_abs_score"]["top30"]
S120, thr = prod(-120); S45, thr45 = prod(-45); TP = pickle.load(open(DEEP + "strong_lab_tapes.pkl", "rb")); TP.update({k: v for k, v in pickle.load(open(DEEP + "strong_opt_tapes.pkl", "rb")).items() if k not in TP})
def sim(w, strong):
    up, pr = TP.get(w, (None, []))
    if up is None or not pr: return None
    sv = S120[w]; a = S45.get(w, np.nan); sd = 0 if sv > 0 else 1; ag = (not np.isfinite(a)) or ((a > 0) == (sv > 0) and (abs(a) >= thr45 if strong else True)); stop = -15 if ag else -44
    rel = np.array([p[0] for p in pr]); o0 = np.array([p[2] == 0 for p in pr], bool); buy = np.array([p[1] == "BUY" for p in pr], bool); px = np.array([p[3] for p in pr]); usd = px * np.array([p[4] for p in pr]); pu = np.where(o0, px, 1 - px); lu = (o0 & buy) | (~o0 & ~buy)
    po = pu if sd == 0 else 1 - pu; tb = lu if sd == 0 else ~lu; last = np.flatnonzero((rel < -118) & (rel >= -178)); won = up if sd == 0 else not up
    if len(last) and ((tb[last[-1]] and po[last[-1]] <= 0.50 + 1e-6) or (not tb[last[-1]] and po[last[-1]] < 0.495)): return ("refused", won, 0.0)
    k = np.flatnonzero(~tb & (rel >= -118) & (rel <= stop) & (po <= 0.50 + 1e-6))
    if not len(k): return ("unfilled", won, 0.0)
    c = np.cumsum(usd[k]); okq = (po[k] < 0.495) | (c >= 50.0)
    if not okq.any(): return ("unfilled", won, 0.0)
    j = int(np.argmax(okq)); return ("filled", won, float(max(c[-1] - 50.0, 0.0)) if c[j] >= 50.0 else float(usd[k[j:]].sum()))
idx = [w for w in S120.index if t0 <= w < t1 and abs(S120[w]) >= thr and (pd.Timestamp(w, unit="s").dayofweek >= 5 or pd.Timestamp(w, unit="s").hour >= 16)]
rows = []
for w in idx:
    a = sim(w, True); b = sim(w, False)
    if a is None: continue
    rows.append(dict(T=w, m=abs(S120[w]) / thr, st=a[0], won=a[1], va=a[2], st_ag=b[0]))
X = pd.DataFrame(rows); X["day"] = pd.to_datetime(X["T"], unit="s").dt.strftime("%Y-%m-%d"); X["wk"] = pd.to_datetime(X["T"], unit="s").dt.to_period("W")
print(f"1) AS DEPLOYED, Nov 10 21:00 - Dec 3: {len(X)} signals (missing tapes {len(idx) - len(X)}), strong-check fills {int((X.st == 'filled').sum())}, refused {int((X.st == 'refused').sum())}")
F = X[X.st == "filled"]; print("   fills by strength (live m):", "  ".join(f"{b}: {len(g)} won {100*g.won.mean():.1f} %" for b, g in F.groupby(pd.cut(F.m, [1, 1.2, 1.4, 1.6, 2.2, 99]), observed=True)))
def dd(x): c = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())
days = pd.date_range("2026-11-10", "2026-12-03").strftime("%Y-%m-%d")
def res(lbl, G, stake, liq=False):
    s_ = np.minimum(stake, G.va.values) if liq else stake; sh = np.maximum(np.floor(s_ / 0.5), 5.0); s_ = sh * 0.5; p = pd.Series(np.where(G.won.values, 1.0, -1.0) * s_ + s_ * 0.007, index=G.index)
    dly = p.groupby(G.day.values).sum().reindex(days, fill_value=0.0); return f"   {lbl:52s} trades {len(G):4d}  win {100*G.won.mean():5.1f} %  profit ${p.sum():+7.0f}  max DD ${dd(dly.values):5.0f}  worst day ${dly.min():+5.0f}  losing days {int((dly < 0).sum()):2d}"
B = F[F.m >= 1.6]; print(res("1.6x rule ($10, x2 from 2.2x)", B, np.where(B.m.values >= 2.2, 20.0, 10.0))); print(res("edge sizing ($8 at 1.6x), live m", F, 8 * mult(F.m.values)))
Fr = F.assign(m=F.m / 1.14); Fr = Fr[Fr.m >= 1.0]; print(res("edge sizing ($8), m recalibrated (/1.14, drops weakest)", Fr, 8 * mult(Fr.m.values)))
print(res("edge sizing ($8), only from 1.3x", F[F.m >= 1.3], 8 * mult(F[F.m >= 1.3].m.values)))
print("   weekly profit, 1.6x rule vs edge sizing:", "  ".join(f"{str(k.start_time.date())[5:]}: {round(a):+d}/{round(b):+d}" for k, a, b in zip(sorted(F.wk.unique()), [ (np.where(g.won, 1, -1) * np.where(g.m >= 2.2, 20, 10)).sum() for _, g in B.groupby("wk")], [(np.where(g.won, 1, -1) * np.maximum(np.floor(8 * mult(g.m.values) / 0.5), 5) * 0.5).sum() for _, g in F.groupby("wk")])))
# ---------------------------------------------------------------- 2) the fill model against the real fills
U = "0x45e17caa9590cd3bcdddda23900f7ed1749e8c96"; rows = []; cur = None
while True:
    d = requests.get("https://data-api.polymarket.com/v2/activity", params=dict(user=U, limit=500, **({"cursor": cur} if cur else {})), timeout=30).json(); rows += d.get("data") or []; pg = d.get("pagination") or {}; cur = pg.get("next_cursor")
    if not pg.get("has_more") or not cur: break
A = pd.DataFrame(rows); A = A[(A.type == "TRADE") & (A.side == "BUY")]; real = set(A.slug.str.extract(r"(\d+)$")[0].astype(int))
R = X[(X["T"] >= t0) & (X["T"] < pd.Timestamp("2026-11-15T04:20").timestamp())].copy(); R["real"] = R["T"].isin(real); R["simf"] = R.st_ag == "filled"
print(f"\n2) FILL MODEL vs REAL FILLS, Nov 10 21:00 - Nov 15 04:20 (the bot ran the agree check then; trading-hour signals only): {len(R)} signals, real fills {int(R.real.sum())}, simulated fills {int(R.simf.sum())}, both {int((R.real & R.simf).sum())}")
for nm, g in R.groupby(pd.cut(R.m, [1, 1.6, 99], labels=["weak 1.0-1.6x", "strong 1.6x+"]), observed=True):
    print(f"   {nm}: signals {len(g)}, real fills {int(g.real.sum())} (won {100*g.won[g.real].mean():.0f} %), simulated {int(g.simf.sum())} (won {100*g.won[g.simf].mean():.0f} %), simulated-only {int((g.simf & ~g.real).sum())}, real-only {int((~g.simf & g.real).sum())}")

# ---------------------------------------------------------------- 3) paired day-bootstrap, research model, Jun 1 - Dec 3
D = pd.read_parquet(DEEP + "dd_trades.parquet"); D["day"] = pd.to_datetime(D["T"], unit="s").dt.strftime("%Y-%m-%d"); F = D[D.st_strong == "filled"]; Bd = F[F.m >= 1.6]
dz = pd.date_range("2026-06-01", "2026-12-03").strftime("%Y-%m-%d")
def daily(G, st): sh = np.maximum(np.floor(st / 0.5), 5.0); return pd.Series(np.where(G.won.values, 1, -1) * sh * 0.5 * 1.007, index=G.index).groupby(G.day.values).sum().reindex(dz, fill_value=0.0).values
a = daily(Bd, np.where(Bd.m.values >= 2.2, 20.0, 10.0)); b = daily(F, 8 * mult(F.m.values)); n = len(dz); pdiff, dda, ddb = [], [], []
for _ in range(4000):
    i = rng.integers(0, n, n); pdiff.append(b[i].sum() - a[i].sum()); dda.append(dd(a[i])); ddb.append(dd(b[i]))
pdiff, dda, ddb = map(np.array, (pdiff, dda, ddb)); print(f"\n3) PAIRED DAY-BOOTSTRAP (same resampled days for both rules, 4,000 runs, research model Jun 1 - Dec 3):")
print(f"   profit, edge sizing minus 1.6x rule: median ${np.median(pdiff):+.0f}, 90 % range ${np.quantile(pdiff,.05):+.0f} .. ${np.quantile(pdiff,.95):+.0f}; edge sizing makes more in {100*(pdiff > 0).mean():.0f} % of runs")
print(f"   max drawdown: 1.6x rule median ${np.median(dda):.0f} (95th pct ${np.quantile(dda,.95):.0f}); edge sizing median ${np.median(ddb):.0f} (95th pct ${np.quantile(ddb,.95):.0f}); edge sizing's drawdown is smaller in {100*(ddb < dda).mean():.0f} % of runs; median ratio {np.median(ddb/np.maximum(dda,1)):.2f}")
print(f"   daily results: std per day 1.6x ${a.std():.1f}, edge ${b.std():.1f}; correlation of the two rules' days {np.corrcoef(a, b)[0,1]:.2f}")
# ---------------------------------------------------------------- 4) concurrency
placed = D[(D.st_strong != "refused")]["T"].values; tt = np.sort(placed); mx = max(int(((tt >= t) & (tt < t + 540)).sum()) for t in tt)
print(f"\n4) CONCURRENCY: most bids placed in any 9-minute span (a bid lives from T-118, a position until about T+400 with redemption): {mx}  (MAX_OPEN = 6)")
