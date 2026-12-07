"""Robustness of edge-proportional sizing (dd_lab.py).  stake = k * (2 p(m) - 1), p(m) = logistic(a + b ln m) fitted on Jun-Sep fills (strong check, all signals
from 1.0x), k set so Jun-Sep profit equals the deployed rule's at $10.  Checks: the fitted curve on each half, the stakes it gives (and Polymarket's 5-share
minimum), month by month against the deployed rule, bigger stakes limited to the dollars really sold into the bid, and variants (power, floor, cap).
  python research/deep/dd_check.py"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
D = pd.read_parquet("/home/user/data/deep/dd_trades.parquet"); D["t"] = pd.to_datetime(D["T"], unit="s"); D["day"] = D.t.dt.strftime("%Y-%m-%d"); D["sel"] = D.t < "2026-10-01"; D["mon"] = D.t.dt.strftime("%b"); rng = np.random.default_rng(11)
F = D[D.st_strong == "filled"].copy(); B = F[F.m >= 1.6]
def fit(X): lr = LogisticRegression(C=1e6).fit(np.log(X[["m"]].values), X.won.values.astype(int)); return lr.intercept_[0], lr.coef_[0][0]
for nm, X in (("Jun-Sep", F[F.sel]), ("Oct-Dec 3", F[~F.sel]), ("all", F)): a, b = fit(X); print(f"curve fitted on {nm:9s}: p(m) = logistic({a:+.3f} {b:+.3f} ln m)  ->  p at 1.0x {1/(1+np.exp(-a)):.3f}, 1.6x {1/(1+np.exp(-(a+b*np.log(1.6)))):.3f}, 2.2x {1/(1+np.exp(-(a+b*np.log(2.2)))):.3f}, 3x {1/(1+np.exp(-(a+b*np.log(3)))):.3f}")
a, b = fit(F[F.sel]); P = lambda m: 1 / (1 + np.exp(-(a + b * np.log(m))))
def dd(x): c = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max()) if len(c) else 0.0
def dd95(p, days): d = pd.Series(p, index=days).groupby(level=0).sum().values; return float(np.quantile([dd(d[rng.integers(0, len(d), len(d))]) for _ in range(3000)], .95))
def base_pnl(X, unit, liq): st = unit * np.where(X.m.values >= 2.2, 2.0, 1.0); s_ = np.minimum(st, X.va_strong.values) if liq else st; return np.where(X.won.values, 1.0, -1.0) * s_ + s_ * 0.007
def edge_pnl(X, k, liq, power=1.0, floor=0.0, cap=1e9): e = np.clip(2 * P(X.m.values) - 1, 0, None) ** power; st = np.clip(k * e, floor, cap); st[e <= 0] = 0; s_ = np.minimum(st, X.va_strong.values) if liq else st; return np.where(X.won.values, 1.0, -1.0) * s_ + s_ * 0.007, st
k10 = base_pnl(B[B.sel], 10, False).sum() / edge_pnl(F[F.sel], 1.0, False)[0].sum(); _, st = edge_pnl(F, k10, False)
print(f"\nk = {k10:.1f}  ->  stake at $10 base: 1.0x ${k10*(2*P(1.0)-1):.2f}, 1.2x ${k10*(2*P(1.2)-1):.2f}, 1.6x ${k10*(2*P(1.6)-1):.2f}, 2.2x ${k10*(2*P(2.2)-1):.2f}, 3.0x ${k10*(2*P(3.0)-1):.2f}, 4.0x ${k10*(2*P(4.0)-1):.2f};  stakes under Polymarket's 5-share minimum ($2.50): {int((st < 2.5).sum())} of {len(st)}; average stake ${st.mean():.2f} (deployed ${np.where(B.m >= 2.2, 20, 10).mean():.2f}); money at stake per day ${st.sum()/186:.0f} (deployed ${np.where(B.m >= 2.2, 20, 10).sum()/186:.0f})")
print("\nMONTH BY MONTH at $10 (profit $):")
r = pd.DataFrame({"deployed": pd.Series(base_pnl(B, 10, False), index=B.index).groupby(B.mon).sum(), "edge-sized": pd.Series(edge_pnl(F, k10, False)[0], index=F.index).groupby(F.mon).sum()}).reindex(["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]).round(); r.loc["total"] = r.sum(); print(r.T.to_string())
print("\nBIGGER STAKES, each order limited to the dollars really sold into the bid (whole period Jun 1 - Dec 3):")
for unit in (10, 50, 100, 200):
    pb = base_pnl(B, unit, unit > 10); pe, _ = edge_pnl(F, k10 * unit / 10, unit > 10)
    print(f"   base ${unit:<4d} deployed: profit ${pb.sum():7,.0f}  DD95 ${dd95(pb, B.day.values):6,.0f}  ratio {pb.sum()/dd95(pb, B.day.values):5.1f}   |   edge-sized: profit ${pe.sum():7,.0f}  DD95 ${dd95(pe, F.day.values):6,.0f}  ratio {pe.sum()/dd95(pe, F.day.values):5.1f}")
print("\nVARIANTS at $10 (each rescaled to the deployed Jun-Sep profit), Oct-Dec 3 / whole period:")
for lbl, kw in (("stake ~ edge (chosen)", {}), ("stake ~ edge^0.5", dict(power=0.5)), ("stake ~ edge^1.5", dict(power=1.5)), ("stake ~ edge, at least $2.50", dict(floor=2.5)), ("stake ~ edge, at most 3x the 1.6x stake", dict(cap=3 * (2 * P(1.6) - 1)))):
    kk = base_pnl(B[B.sel], 10, False).sum() / edge_pnl(F[F.sel], 1.0, False, **{**kw, "cap": kw.get("cap", 1e9) / 1.0})[0].sum() if "cap" not in kw else None
    if kk is None:      # with a cap the scale and the cap interact: search the scale
        cs = np.linspace(5, 120, 300); vals = [edge_pnl(F[F.sel], c, False, cap=3 * c * (2 * P(1.6) - 1))[0].sum() for c in cs]; kk = cs[int(np.argmin(np.abs(np.array(vals) - base_pnl(B[B.sel], 10, False).sum())))]; kw = dict(cap=3 * kk * (2 * P(1.6) - 1))
    out = []
    for nm, X in (("Oct-Dec", F[~F.sel]), ("all", F)): p, _ = edge_pnl(X, kk, False, **kw); out.append(f"{nm}: ${p.sum():,.0f}, DD95 ${dd95(p, X.day.values):,.0f}")
    print(f"   {lbl:42s} " + "  |  ".join(out))
pb = base_pnl(B[~B.sel], 10, False); print(f"   {'deployed rule':42s} Oct-Dec: ${pb.sum():,.0f}, DD95 ${dd95(pb, B[~B.sel].day.values):,.0f}  |  all: ${base_pnl(B, 10, False).sum():,.0f}, DD95 ${dd95(base_pnl(B, 10, False), B.day.values):,.0f}")
