"""The live model for a month, built exactly like the walk-forward research model of that month (research/deep/wf_rebuild.py): trained on every window that
ended at least a day before the month starts (all grid phases), 300 rounds, huber on the vol-standardised TWAP move; tier thresholds = quantiles of |score| of
the walk-forward out-of-sample scores of all earlier months (the threshold the research used for that month).
  python scripts/train_month_model.py 2026-12   ->  models/ourcase_BTC_d-120_live.* and models/ourcase_BTC_d-45_live.*"""
import sys, glob, json, numpy as np, pandas as pd, lightgbm as lgb
MONTH = sys.argv[1]; DEEP = "/home/user/data/deep"; OUT = "/home/user/polybtcmodel/models"; m0 = int(pd.Timestamp(MONTH + "-01").timestamp())
LGB = dict(learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, max_bin=63, verbose=-1, num_threads=4, objective="huber", alpha=1.5)
for dec, phases, oosf in ((-120, (0, 120, 240), "ourcase_BTC_d-120_ph3"), (-45, (0, 60, 120, 180, 240), "ourcase_BTC_ph5")):
    dt_ = "" if dec == -45 else f"d{dec}_"; D = pd.concat([pd.read_parquet(f) for p in phases for f in glob.glob(f"{DEEP}/feats_BTC_{dt_}ph{p}_*.parquet")], ignore_index=True).sort_values("T").reset_index(drop=True)
    LAB = ["T", "phase", "y_twap", "x_twap", "y_pt", "x_pt", "x_dec", "price"]; F = [c for c in D.columns if c not in LAB and D[c].std() > 0 and c not in ("e", "x_bps", "x_v", "wmax_v", "wmin_v", "ncross", "fup", "tsc")]
    tr = D["T"].values + 300 < m0 - 86400; x = D.x_twap.values; A = np.column_stack([np.ones(len(D)), D.lrv_300.values, D.lrv_3600.values]); coef = np.linalg.lstsq(A[tr], np.log(np.abs(x[tr]) + 0.3), rcond=None)[0]; z = np.clip(x / np.exp(A @ coef), -4, 4)
    b = lgb.train(LGB, lgb.Dataset(D.loc[tr, F].values.astype(np.float32), z[tr]), 300)
    oos = pd.read_parquet(f"{DEEP}/{oosf}.parquet"); a = np.abs(oos[oos.ym < MONTH].lgb_reg300.dropna().values)
    meta = dict(asset="BTC", decision_offset=dec, rows=int(tr.sum()), phases=list(phases), trained_through=str(pd.to_datetime(D["T"].values[tr].max(), unit="s")), features=F, scale_coef=[float(c) for c in coef],
                tier_abs_score={"top5": float(np.quantile(a, 0.95)), "top15": float(np.quantile(a, 0.85)), "top30": float(np.quantile(a, 0.70))}, tier_source=f"walk-forward OOS scores {oos.ym.min()}..{pd.Timestamp(m0 - 86400, unit='s'):%Y-%m}",
                params="lgb huber 300 rounds, lr 0.02, 15 leaves, min_data 400, ff 0.5, bag 0.7, l2 50 (scripts/train_month_model.py, as research/deep/wf_rebuild.py)", month=MONTH)
    b.save_model(f"{OUT}/ourcase_BTC_d{dec}_live.txt"); json.dump(meta, open(f"{OUT}/ourcase_BTC_d{dec}_live.json", "w"), indent=1)
    te = (D["T"].values >= m0) & (D.phase.values == 0); s = b.predict(D.loc[te, F].values.astype(np.float32)); w = oos.set_index("T").lgb_reg300.reindex(D["T"].values[te]).values
    print(f"T{dec}: trained on {int(tr.sum())} windows through {meta['trained_through']}, {len(F)} features; thresholds {meta['tier_abs_score']}; on {int(te.sum())} windows of {MONTH} so far its scores vs the research model's: correlation {np.corrcoef(s, w)[0,1]:.6f}, max difference {np.nanmax(np.abs(s - w)):.2e}", flush=True)
