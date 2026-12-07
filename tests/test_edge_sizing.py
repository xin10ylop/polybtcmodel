"""Rule A edge sizing (A_SIZING=edge): stake multiplier = (2p(m)-1)/(2p(ref)-1) with p(m) = logistic(a + b ln m); 1 at the reference multiple, smaller below,
larger above, at most 5; default sizing unchanged.   python tests/test_edge_sizing.py"""
import os, sys, tempfile
import numpy as np
os.environ.update(PAPER_DIR=tempfile.mkdtemp(prefix="edge_test_"), A_SIZING="edge"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "polybtc")); import paper_trader as pt
R = []
def check(nm, c): R.append(bool(c)); print(("PASS " if c else "FAIL ") + nm)
thr = 0.0700; mt = lambda m: pt.a_stake_mult(m * thr, thr)
P = lambda m: 1 / (1 + np.exp(-(0.112 + 0.310 * np.log(m)))); exp = lambda m: (2 * P(m) - 1) / (2 * P(1.6) - 1)
check("1.0 at the reference (1.6x)", abs(mt(1.6) - 1.0) < 1e-9)
check("matches the fitted curve at 1.0x, 1.3x, 2.2x, 3x", all(abs(mt(m) - exp(m)) < 1e-9 for m in (1.0, 1.3, 2.2, 3.0)))
check("1.0x is about 0.44, 2.2x about 1.37, 3x about 1.74", abs(mt(1.0) - 0.436) < 0.01 and abs(mt(2.2) - 1.375) < 0.01 and abs(mt(3.0) - 1.736) < 0.01)
check("larger for stronger signals, either side", mt(1.2) < mt(1.6) < mt(2.0) < mt(3.0) and abs(pt.a_stake_mult(-0.154, thr) - mt(2.2)) < 1e-9)
check("never above 5", mt(1e6) <= 5.0)
check("no score -> 1", pt.a_stake_mult(float("nan"), thr) == 1.0 and pt.a_stake_mult(None, thr) == 1.0)
pt.A_SIZING = "flat"; check("A_SIZING=flat keeps the old behaviour (1, or the doubling when A_STRONG_X is set)", pt.a_stake_mult(0.3, thr) in (1.0, pt.A_STRONG_MULT))
print(f"{sum(R)}/{len(R)} checks passed"); sys.exit(0 if all(R) else 1)
