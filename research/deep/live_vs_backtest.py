"""Why the 1.6x rule beat the current rule in the live weeks when the backtest says the opposite.  The two differ in two ways only: (a) the current rule also
trades the weaker signals (1.0x - 1.6x the threshold), (b) the 1.6x rule's stricter T-45 check.  Splits the live result (Nov 10 21:00 - Dec 3, official data,
real Polymarket tape, same fill rule as live_period.py) into those parts, by signal strength, and checks the pipeline for things that could differ from the
backtest (signal counts, threshold share, refusal rate, fill rate).     python research/deep/live_vs_backtest.py"""
import sys, glob, json, pickle, numpy as np, pandas as pd, lightgbm as lgb
DEEP = "/home/user/data/deep/"; MOD = "/home/user/polybtcmodel/models/"; t0 = pd.Timestamp("2026-11-10T21:00").timestamp(); t1 = pd.Timestamp("2026-12-04").timestamp()
def prod(dec):
    F = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{DEEP}live_check_feats_d{dec}_*.parquet"))]).drop_duplicates("T", keep="last").set_index("T").sort_index(); meta = json.load(open(f"{MOD}ourcase_BTC_d{dec}_live.json"))
    return pd.Series(lgb.Booster(model_file=f"{MOD}ourcase_BTC_d{dec}_live.txt").predict(F[meta["features"]].values), index=F.index), meta["tier_abs_score"]["top30"], F.x_twap
S120, thr, X120 = prod(-120); S45, thr45, _ = prod(-45); TP = pickle.load(open(f"{DEEP}strong_lab_tapes.pkl", "rb"))
idx = [w for w in S120.index if t0 <= w < t1]; tt = pd.to_datetime(idx, unit="s"); good = np.asarray((tt.dayofweek >= 5) | (tt.hour >= 16)); s = S120.reindex(idx).values; x = X120.reindex(idx).values
nd = len(np.unique(tt[good].normalize())); print(f"live period: {len(idx)} windows, {nd} days with trading hours; signals/day {(good & (np.abs(s) >= thr)).sum()/nd:.1f} (backtest about 45); share of trading-hour windows that are signals {100*(np.abs(s[good]) >= thr).mean():.1f} % (designed 30 %); of the signals, share at 1.6x+ {100*(np.abs(s[good]) >= 1.6*thr).mean()/max((np.abs(s[good]) >= thr).mean(),1e-9):.1f} %")
def sim(w, strong):
    up, pr = TP.get(w, (None, []))
    if up is None or not pr: return "no data", None
    sv = S120[w]; a = S45.get(w, np.nan); sd = 0 if sv > 0 else 1; ag = (not np.isfinite(a)) or ((a > 0) == (sv > 0) and (abs(a) >= thr45 if strong else True)); stop = -15 if ag else -44
    rel = np.array([p[0] for p in pr]); o0 = np.array([p[2] == 0 for p in pr], bool); buy = np.array([p[1] == "BUY" for p in pr], bool); px = np.array([p[3] for p in pr]); usd = px * np.array([p[4] for p in pr]); pu = np.where(o0, px, 1 - px); lu = (o0 & buy) | (~o0 & ~buy)
    po = pu if sd == 0 else 1 - pu; tb = lu if sd == 0 else ~lu; last = np.flatnonzero((rel < -118) & (rel >= -178))
    if len(last) and ((tb[last[-1]] and po[last[-1]] <= 0.50 + 1e-6) or (not tb[last[-1]] and po[last[-1]] < 0.495)): return "refused", None
    k = np.flatnonzero(~tb & (rel >= -118) & (rel <= stop) & (po <= 0.50 + 1e-6))
    if not len(k): return "not filled", None
    c = np.cumsum(usd[k]); okq = (po[k] < 0.495) | (c >= 50.0)
    return ("filled", up if sd == 0 else not up) if okq.any() else ("not filled", None)
R = []
for w, g, sv, xv in zip(idx, good, s, x):
    if not g or abs(sv) < thr or xv == 0: continue
    m = abs(sv) / thr; st, won = sim(w, False); st2, won2 = sim(w, True)
    R.append(dict(T=w, m=m, right=(sv > 0) == (xv > 0), st=st, won=won, st_strong=st2, won_strong=won2))
R = pd.DataFrame(R); R["bucket"] = pd.cut(R.m, [1.0, 1.35, 1.6, 2.2, 99], labels=["1.0-1.35x", "1.35-1.6x", "1.6-2.2x", "2.2x+"], right=False)
print(f"\nrefused {100*(R.st == 'refused').mean():.0f} % of signals (backtest model 10 %, live bot 31 %); filled {100*(R.st == 'filled').mean():.0f} % (backtest 46 %); no tape {int((R.st == 'no data').sum())}")
BT = {"1.0-1.35x": (53.5, 54.2), "1.35-1.6x": (55.5, 54.9), "1.6-2.2x": (59.0, 58.6), "2.2x+": (60.6, 63.2)}       # backtest Jun-Nov: signals right % / fills won % (stake_by_score.py, strong_lab.py)
print("\nBY SIGNAL STRENGTH, live period vs backtest (current rule's T-45 check):")
rows = []
for b, g in R.groupby("bucket", observed=True):
    f = g[g.st == "filled"]; rows.append({"strength": b, "signals": len(g), "signals right % LIVE": round(100 * g.right.mean(), 1), "BACKTEST": BT[b][0], "fills": len(f), "fills won % LIVE": round(100 * f.won.mean(), 1), "BACKTEST ": BT[b][1], "$10 flat LIVE": int(np.where(f.won.astype(bool), 10, -10).sum())})
print(pd.DataFrame(rows).to_string(index=False))
w_ = R[(R.m < 1.6) & (R.st == "filled")]; s_ = R[(R.m >= 1.6) & (R.st == "filled")]; s2 = R[(R.m >= 1.6) & (R.st_strong == "filled")]; dbl = lambda g, col: int((np.where(g[col].astype(bool), 10, -10) * np.where(g.m >= 2.2, 2, 1)).sum())
print(f"\nDECOMPOSITION at $10 with the strongest doubled:\n   current rule = weaker signals (1.0-1.6x) {dbl(w_, 'won'):+d} ({len(w_)} fills, {100*w_.won.mean():.1f} % won) + stronger signals with the normal check {dbl(s_, 'won'):+d} ({len(s_)} fills, {100*s_.won.mean():.1f} % won) = {dbl(w_, 'won') + dbl(s_, 'won'):+d}")
print(f"   1.6x rule    = stronger signals with the strict check {dbl(s2, 'won_strong'):+d} ({len(s2)} fills, {100*s2.won_strong.mean():.1f} % won)")
c = R[(R.m >= 1.6) & (R.st == "filled") & (R.st_strong != "filled")]; print(f"   the strict check removed {len(c)} fills of strong signals, which won {100*c.won.mean():.1f} % ({dbl(c, 'won'):+d})")
R["wk"] = pd.to_datetime(R["T"], unit="s").dt.to_period("W-FRI"); print("\nweaker signals (1.0-1.6x) by week: " + "  ".join(f"{str(p.start_time.date())[5:]}: right {100*g.right.mean():.0f} %, fills {int((g.st == 'filled').sum())} won {100*g.won[g.st == 'filled'].mean():.0f} %" for p, g in R[R.m < 1.6].groupby("wk")))
print("stronger signals (1.6x+) by week:  " + "  ".join(f"{str(p.start_time.date())[5:]}: right {100*g.right.mean():.0f} %, fills {int((g.st == 'filled').sum())} won {100*g.won[g.st == 'filled'].mean():.0f} %" for p, g in R[R.m >= 1.6].groupby("wk")))
from scipy.stats import binom
f = R[(R.m < 1.6) & (R.st == "filled")]; n, k = len(f), int(f.won.sum()); print(f"\nchance that the weaker signals' fills win {100*k/n:.1f} % or less in {n} trades if their true rate is the backtest's 54.5 %: {100*binom.cdf(k, n, 0.545):.1f} %")
# the threshold check: the production model's scores against the stored threshold
q = np.quantile(np.abs(s[good]), 0.70); print(f"\nTHRESHOLD: stored {thr:.4f} (from the walk-forward model's scores, Aug - Nov); the production model's own top-30 % cut in these weeks is {q:.4f} = {q/thr:.2f}x the stored one")
for mm in (1.0, q / thr, 1.2, 1.35):
    f = R[(R.m >= mm) & (R.st == "filled")]; print(f"   current rule from {mm:.2f}x: {len(f)} fills, won {100*f.won.mean():.1f} %, $10 strongest doubled {dbl(f, 'won'):+d}")
