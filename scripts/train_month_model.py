"""The live model for a month, built exactly like the walk-forward research model of that month (research/deep/wf_rebuild.py): trained on every window that
ended at least a day before the month starts (all grid phases), 300 rounds, huber on the vol-standardised TWAP move; tier thresholds = quantiles of |score| of
the walk-forward out-of-sample scores of all earlier months (the threshold the research used for that month).
  python scripts/train_month_model.py 2026-12 [deep_dir] [out_dir]   ->  <out_dir>/ourcase_BTC_d-120_live.* and ourcase_BTC_d-45_live.*
Defaults: deep_dir /home/user/data/deep (feats_*.parquet + the two OOS parquets), out_dir models/.
Memory-lean (one feature file in memory at a time + the float32 training matrix) so it also runs next to the bot on a small box
(scripts/monthly_refresh.py).  Same rows in the same order (sorted by window start) as the research script, so the model is the same."""
import os, sys, glob, json, numpy as np, pandas as pd, lightgbm as lgb, pyarrow.parquet as pq

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECS = ((-120, (0, 120, 240), "ourcase_BTC_d-120_ph3"), (-45, (0, 60, 120, 180, 240), "ourcase_BTC_ph5"))
LGB = dict(learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, max_bin=63, verbose=-1, num_threads=4, objective="huber", alpha=1.5)
LAB = ["T", "phase", "y_twap", "x_twap", "y_pt", "x_pt", "x_dec", "price"]; DROP = ("e", "x_bps", "x_v", "wmax_v", "wmin_v", "ncross", "fup", "tsc")


def feat_files(deep, dec, phases):
    dt_ = "" if dec == -45 else f"d{dec}_"
    return sorted(f for p in phases for f in glob.glob(f"{deep}/feats_BTC_{dt_}ph{p}_*.parquet"))


def feature_list(files):
    """The research rule: every non-label column that is not constant (std > 0) over all rows."""
    cols = [c for c in pq.read_schema(files[0]).names if c not in LAB and c not in DROP]; n = np.zeros(len(cols)); s = np.zeros(len(cols)); q = np.zeros(len(cols))
    for f in files:
        X = pd.read_parquet(f, columns=cols)
        for j, c in enumerate(cols):
            v = X[c].values.astype(np.float64); v = v[np.isfinite(v)]; n[j] += len(v); s[j] += v.sum(); q[j] += (v * v).sum()
    mu = s / np.maximum(n, 1); var = q / np.maximum(n, 1) - mu ** 2
    return [c for c, v, k, m in zip(cols, var, n, mu) if k > 1 and v > 1e-12 * (1.0 + m * m)]


def load_train(files, F, m0):
    """Float32 matrix of the training rows (window ended > 1 day before m0) in ascending T, plus T, x_twap, lrv_300, lrv_3600."""
    Ts = [pd.read_parquet(f, columns=["T"])["T"].values for f in files]; T = np.concatenate(Ts)
    if len(np.unique(T)) != len(T): raise ValueError("duplicate windows across feature files: " + ", ".join(os.path.basename(f) for f in files))
    keep = T + 300 < m0 - 86400; order = np.argsort(T[keep], kind="stable"); rank = np.empty(len(order), np.int64); rank[order] = np.arange(len(order))
    n = int(keep.sum()); X = np.empty((n, len(F)), np.float32); x = np.empty(n); l3 = np.empty(n, np.float32); l36 = np.empty(n, np.float32); TT = np.empty(n, np.int64); o = 0
    for f, t in zip(files, Ts):
        k = t + 300 < m0 - 86400; m = int(k.sum())
        if m:
            tb = pq.read_table(f, columns=list(dict.fromkeys(F + ["x_twap", "lrv_300", "lrv_3600"]))); pos = rank[o:o + m]; idx = np.flatnonzero(k)
            for j, c in enumerate(F): X[pos, j] = tb.column(c).to_numpy().astype(np.float32, copy=False)[idx]      # column by column: no second copy of the file
            x[pos] = tb.column("x_twap").to_numpy()[idx]; l3[pos] = tb.column("lrv_300").to_numpy()[idx]; l36[pos] = tb.column("lrv_3600").to_numpy()[idx]; TT[pos] = t[k]; del tb
        o += m
    return X, TT, x, l3, l36


def train_one(deep, dec, phases, oos_path, month, F=None, threads=4, oos_extra=None):
    """Returns (booster, meta).  `F`: feature list (default: the research rule on these files).  `oos_extra`: DataFrame of OOS rows to add before the thresholds."""
    m0 = int(pd.Timestamp(month + "-01").timestamp()); files = feat_files(deep, dec, phases)
    if not files: raise FileNotFoundError(f"no feature files for T{dec} in {deep}")
    F = F or feature_list(files); X, T, x, l3, l36 = load_train(files, F, m0)
    A = np.column_stack([np.ones(len(x)), l3, l36]); coef = np.linalg.lstsq(A, np.log(np.abs(x) + 0.3), rcond=None)[0]; z = np.clip(x / np.exp(A @ coef), -4, 4); del A
    P = dict(LGB, num_threads=threads); ds = lgb.Dataset(X, z, params=P).construct(); del X                     # binned copy (1 byte a value) only, from here
    b = lgb.train(P, ds, 300); rows = len(z); del ds
    oos = pd.read_parquet(oos_path) if os.path.exists(oos_path) else pd.DataFrame({"ym": pd.Series([], dtype=object), "lgb_reg300": pd.Series([], dtype=float)})
    if oos_extra is not None and len(oos_extra): oos = pd.concat([oos, oos_extra], ignore_index=True)
    a = np.abs(oos[oos.ym < month].lgb_reg300.dropna().values)
    meta = dict(asset="BTC", decision_offset=dec, rows=int(rows), phases=list(phases), trained_through=str(pd.to_datetime(T.max(), unit="s")), features=F, scale_coef=[float(c) for c in coef],
                tier_abs_score={k: (float(np.quantile(a, q)) if len(a) else float("nan")) for k, q in (("top5", 0.95), ("top15", 0.85), ("top30", 0.70))}, tier_source=f"walk-forward OOS scores {oos.ym.min()}..{pd.Timestamp(m0 - 86400, unit='s'):%Y-%m}",
                params="lgb huber 300 rounds, lr 0.02, 15 leaves, min_data 400, ff 0.5, bag 0.7, l2 50 (scripts/train_month_model.py, as research/deep/wf_rebuild.py)", month=month)
    return b, meta


def save(b, meta, out, dec):
    os.makedirs(out, exist_ok=True); b.save_model(f"{out}/ourcase_BTC_d{dec}_live.txt"); json.dump(meta, open(f"{out}/ourcase_BTC_d{dec}_live.json", "w"), indent=1)


if __name__ == "__main__":
    MONTH = sys.argv[1]; DEEP = sys.argv[2] if len(sys.argv) > 2 else "/home/user/data/deep"; OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "models"); m0 = int(pd.Timestamp(MONTH + "-01").timestamp())
    for dec, phases, oosf in SPECS:
        b, meta = train_one(DEEP, dec, phases, f"{DEEP}/{oosf}.parquet", MONTH, threads=int(os.environ.get("TRAIN_THREADS", "4"))); save(b, meta, OUT, dec)
        msg = f"T{dec}: trained on {meta['rows']} windows through {meta['trained_through']}, {len(meta['features'])} features; thresholds {meta['tier_abs_score']}"
        oos = pd.read_parquet(f"{DEEP}/{oosf}.parquet").set_index("T"); f0 = [f for f in feat_files(DEEP, dec, (0,))]
        P = pd.concat([pd.read_parquet(f) for f in f0], ignore_index=True); P = P[P["T"] >= m0]
        if len(P):
            s = b.predict(P[meta["features"]].values.astype(np.float32)); w = oos.lgb_reg300.reindex(P["T"].values).values; ok = np.isfinite(w)
            if ok.sum() > 1: msg += f"; on {int(ok.sum())} windows of {MONTH} so far vs the research model: correlation {np.corrcoef(s[ok], w[ok])[0,1]:.6f}, max difference {np.nanmax(np.abs(s[ok] - w[ok])):.2e}"
        print(msg, flush=True)
