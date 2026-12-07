"""Drawdown lab.  Base: the deployed rule (signals from 1.6x, the strong T-45 check, stake doubled from 2.2x), $10, Jun 1 - Dec 3, trading hours, walk-forward
scores, real Polymarket tape (dd_data.py).  Drawdown measured two ways: the one the history happened to show, and DD95 = the 95th percentile of the max drawdown
over 4,000 reshuffles of whole days (less luck-dependent).  Every idea is scored on Jun 1 - Sep 30 (where any setting is chosen) and Oct 1 - Dec 3.
  python research/deep/dd_lab.py"""
import pickle, numpy as np, pandas as pd
DEEP = "/home/user/data/deep/"; D = pd.read_parquet(DEEP + "dd_trades.parquet"); TP = pickle.load(open(DEEP + "strong_opt_tapes.pkl", "rb"))
D["t"] = pd.to_datetime(D["T"], unit="s"); D["day"] = D.t.dt.strftime("%Y-%m-%d"); D["sel"] = D.t < "2026-10-01"; rng = np.random.default_rng(7)
fee = lambda p: 0.07 * p * (1 - p)
def exit_price(w, side, t0=-43):      # what our shares sell for right after T-43: first sale of our side stamped 5-20 s later, fee off
    up, pr = TP[w]; best = None
    for rel, sd, oi, px, sz in pr:
        po = px if oi == side else 1 - px; sold = (oi == side and sd == "SELL") or (oi != side and sd == "BUY")
        if sold and t0 + 5 <= rel < t0 + 20: best = po; break
    return np.nan if best is None else best - fee(best)
D["exit_px"] = [exit_price(w, s) if st == "filled" else np.nan for w, s, st in zip(D["T"], D.side, D.st_strong)]
def dd(x): c = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max()) if len(c) else 0.0
def stats(p, days, lbl):
    ser = pd.Series(p.values, index=days.values).groupby(level=0).sum(); d = ser.values; bs = [dd(d[rng.integers(0, len(d), len(d))]) for _ in range(4000)]
    wk = pd.Series(d, index=pd.to_datetime(ser.index)).resample("W").sum()
    return {"version": lbl, "profit": round(p.sum()), "DD seen": round(dd(d)), "DD95": round(np.quantile(bs, .95)), "profit/DD95": round(p.sum() / np.quantile(bs, .95), 2), "worst day": round(d.min()), "losing weeks": f"{int((wk < 0).sum())}/{len(wk)}"}
def pnl(F, stake, exit_mask=None):
    win = np.where(F.won.values, 1.0, -1.0) * stake + stake * 0.007
    if exit_mask is not None:
        sh = stake / 0.5; out = sh * F.exit_px.values - stake; win = np.where(exit_mask & np.isfinite(F.exit_px.values), out, win)
    return pd.Series(win, index=F.index)
def report(name, mk):
    rows = []
    for per, msk in (("Jun-Sep", D.sel), ("Oct-Dec 3", ~D.sel), ("ALL", np.ones(len(D), bool))):
        F, p = mk(D[msk]); r = stats(p, F.day, name); r["period"] = per; r["trades"] = len(F); rows.append(r)
    return rows
base_f = lambda X: X[(X.st_strong == "filled") & (X.m >= 1.6)]
def base(X): F = base_f(X); return F, pnl(F, np.where(F.m >= 2.2, 20.0, 10.0))
early_dis = lambda F: (F.ft_strong.values < -44) & (F.m45.values < 0)
def exit_dis(X): F = base_f(X); return F, pnl(F, np.where(F.m >= 2.2, 20.0, 10.0), early_dis(F))
def exit_weak(X): F = base_f(X); return F, pnl(F, np.where(F.m >= 2.2, 20.0, 10.0), (F.ft_strong.values < -44) & (F.m45.values < 0.5))
R = report("deployed (1.6x, strong check, x2 from 2.2x)", base) + report("+ sell at T-43 when the T-45 model disagrees", exit_dis) + report("+ sell at T-43 when T-45 disagrees or agrees weakly (<0.5x)", exit_weak)
pd.set_option("display.width", 250); print(pd.DataFrame(R)[["period", "version", "trades", "profit", "DD seen", "DD95", "profit/DD95", "worst day", "losing weeks"]].to_string(index=False))
F = base_f(D); m = early_dis(F); print(f"\nfilled before T-44 and then contradicted by the T-45 model: {int(m.sum())} of {len(F)} trades; won {100*F.won[m].mean():.1f} % (Jun-Sep {100*F.won[m & F.sel.values].mean():.1f} %, Oct-Dec {100*F.won[m & ~F.sel.values].mean():.1f} %); sale price at T-43 after the fee: median {np.nanmedian(F.exit_px[m]):.3f}, known for {100*np.isfinite(F.exit_px[m]).mean():.0f} %")
D.to_parquet(DEEP + "dd_trades.parquet", index=False)

# ---------------------------------------------------------------- sizing by edge: stake proportional to (2p - 1), p estimated on Jun-Sep only
print("\nSIZING BY EDGE (p by signal strength, estimated on Jun 1 - Sep 30 fills only; stakes scaled so Jun-Sep profit equals the deployed rule's)")
from sklearn.linear_model import LogisticRegression
def fitp(chk, mmin):
    F = D[(D[f"st_{chk}"] == "filled") & D.sel & (D.m >= mmin)]; lr = LogisticRegression(C=1.0).fit(np.log(F[["m"]].values), F.won.values.astype(int)); return lambda m: lr.predict_proba(np.log(np.asarray(m).reshape(-1, 1)))[:, 1]
BUCK = [1.0, 1.2, 1.4, 1.6, 1.8, 2.2, 3.0, 99]
def fitb(chk, shrink=100):
    F = D[(D[f"st_{chk}"] == "filled") & D.sel]; p0 = F.won.mean(); b = pd.cut(F.m, BUCK); g = F.groupby(b, observed=True).won.agg(["sum", "size"]); ps = (g["sum"] + shrink * p0) / (g["size"] + shrink)
    return lambda m: ps.reindex(pd.cut(pd.Series(np.asarray(m)), BUCK)).values
def scheme(chk, mmin, pf, power=1.0, cap=4.0):
    def mk(X):
        F = X[(X[f"st_{chk}"] == "filled") & (X.m >= mmin)]; e = np.clip(2 * pf(F.m.values) - 1, 0, None) ** power; return F, e
    Fs, es = mk(D[D.sel]); Fb, eb = base(D[D.sel]); k = pnl(Fb, np.where(Fb.m >= 2.2, 20.0, 10.0)).sum() / max(pnl(Fs, es).sum(), 1e-9)
    def run(X):
        F, e = mk(X); st = np.minimum(k * e, cap * 10.0); return F, pnl(F, st)
    return run, k
rows = []
for lbl, chk, mmin, pf in (("logistic p, strong check, from 1.6x", "strong", 1.6, fitp("strong", 1.6)), ("logistic p, strong check, from 1.2x", "strong", 1.2, fitp("strong", 1.0)), ("logistic p, strong check, from 1.0x", "strong", 1.0, fitp("strong", 1.0)),
                           ("logistic p, agree check, from 1.0x", "agree", 1.0, fitp("agree", 1.0)), ("bucket p (shrunk), strong check, from 1.0x", "strong", 1.0, fitb("strong")), ("bucket p (shrunk), strong check, from 1.6x", "strong", 1.6, fitb("strong"))):
    run, k = scheme(chk, mmin, pf); rows += report(lbl, run)
rows += report("deployed (1.6x, strong check, x2 from 2.2x)", base)
print(pd.DataFrame(rows)[["period", "version", "trades", "profit", "DD seen", "DD95", "profit/DD95", "worst day", "losing weeks"]].to_string(index=False))
