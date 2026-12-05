"""Walk-forward scores of the two production model types, rebuilt from scratch (same recipe as research/deep/ourcase_model.py with BOOK=0, LEARNERS=lgb_reg,
ROUNDS=300): monthly models from Oct 2025, each trained on every window that ended a day before its month (all grid phases), scoring phase 0 of the month.
  DEC=-120 PHASES=0,120,240 python research/deep/wf_rebuild.py  ->  /home/user/data/deep/ourcase_BTC_d-120_ph3.parquet
  DEC=-45 PHASES=0,60,120,180,240 python research/deep/wf_rebuild.py  ->  /home/user/data/deep/ourcase_BTC_ph5.parquet"""
import os, glob, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
DEEP = "/home/user/data/deep"; DEC = int(os.environ.get("DEC", "-120")); PH = [int(p) for p in os.environ.get("PHASES", "0,120,240").split(",")]; DT = "" if DEC == -45 else f"d{DEC}_"
OUT = f"{DEEP}/ourcase_BTC_{DT}ph{len(PH)}.parquet"
D = pd.concat([pd.read_parquet(f) for p in PH for f in glob.glob(f"{DEEP}/feats_BTC_{DT}ph{p}_*.parquet")], ignore_index=True).sort_values("T").reset_index(drop=True)
LAB = ["T", "phase", "y_twap", "x_twap", "y_pt", "x_pt", "x_dec", "price"]; F = [c for c in D.columns if c not in LAB and D[c].std() > 0 and c not in ("e", "x_bps", "x_v", "wmax_v", "wmin_v", "ncross", "fup", "tsc")]
X = D[F].values.astype(np.float32); x = D.x_twap.values; Tt = D["T"].values; D["ym"] = pd.to_datetime(D["T"], unit="s").dt.strftime("%Y-%m"); P = np.full(len(D), np.nan)
LGB = dict(learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, max_bin=63, verbose=-1, num_threads=int(os.environ.get("THREADS", "4")), objective="huber", alpha=1.5)
A = np.column_stack([np.ones(len(D)), D.lrv_300.values, D.lrv_3600.values])
for mo in [m for m in sorted(D.ym.unique()) if m >= "2025-10"]:
    m0 = int(pd.Timestamp(mo + "-01").timestamp()); tr = Tt + 300 < m0 - 86400; te = (D.ym.values == mo) & (D.phase.values == 0)
    coef = np.linalg.lstsq(A[tr], np.log(np.abs(x[tr]) + 0.3), rcond=None)[0]; z = np.clip(x / np.exp(A @ coef), -4, 4)
    P[te] = lgb.train(LGB, lgb.Dataset(X[tr], z[tr]), 300).predict(X[te]); print(f"  DEC {DEC} {mo}: train {int(tr.sum())}, test {int(te.sum())}", flush=True)
k = (D.phase.values == 0) & np.isfinite(P); pd.DataFrame({"T": Tt[k], "ym": D.ym.values[k], "y_twap": D.y_twap.values[k], "x_twap": x[k], "lgb_reg300": P[k]}).to_parquet(OUT, index=False)
print(f"wrote {OUT}: {int(k.sum())} windows, {len(F)} features ({'f_disp15 in' if 'f_disp15' in F else 'no f_disp15'})")
