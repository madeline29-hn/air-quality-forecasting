#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chạy:
  python step2_pipeline.py --raw-dir /kaggle/input --out-dir /kaggle/working --mode both --leakage-test
"""
import argparse
import glob
import hashlib
import json
import os
import random
import tempfile
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# ----------------------------------------------------------------------------
# 0. HẰNG SỐ
# ----------------------------------------------------------------------------
RANDOM_SEED = 42
GAP_THRESHOLD = 20
HORIZONS = list(range(1, 25))

TRAIN_START = pd.Timestamp("2013-03-01 00:00:00")
TRAIN_END = pd.Timestamp("2016-02-29 23:00:00")
VAL_START = pd.Timestamp("2016-03-01 00:00:00")
VAL_END = pd.Timestamp("2016-08-31 23:00:00")
TEST_START = pd.Timestamp("2016-09-01 00:00:00")

HOLDOUT_STATIONS = ["Gucheng", "Dingling"]

# station: (latitude, longitude, zone)  — theo Mục 2.3 của spec
STATIONS = {
    "Aotizhongxin": (39.982, 116.397, "Urban"),
    "Dongsi": (39.929, 116.417, "Urban"),
    "Guanyuan": (39.929, 116.339, "Urban"),
    "Gucheng": (39.914, 116.184, "Urban"),
    "Nongzhanguan": (39.937, 116.461, "Urban"),
    "Tiantan": (39.886, 116.407, "Urban"),
    "Wanliu": (39.987, 116.287, "Urban"),
    "Wanshouxigong": (39.878, 116.352, "Urban"),
    "Changping": (40.217, 116.230, "Suburban"),
    "Huairou": (40.328, 116.628, "Suburban"),
    "Shunyi": (40.127, 116.655, "Suburban"),
    "Dingling": (40.292, 116.220, "Rural"),
}
ZONE_CODE = {"Rural": 0, "Suburban": 1, "Urban": 2}

CONT_VARS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
             "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
OTHER_POLLUTANTS = ["PM10", "SO2", "NO2", "CO", "O3"]

WD_TO_DEG = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

# Số liệu EDA đã kiểm chứng (để so khớp sau khi chạy trên dữ liệu thật)
EXPECTED_MISSING_PCT = {"CO": 4.92, "O3": 3.16, "NO2": 2.88, "SO2": 2.14,
                        "PM2.5": 2.08, "PM10": 1.53}
EXPECTED_SPLIT_ROWS = {"train": 315648, "val": 52992, "test": 52128}

PM25_LAGS = [0, 1, 2, 3, 6, 12, 24]
OTHER_LAGS = [0, 1, 6, 24]
ROLL_WINDOWS = [3, 6, 24]

FEATURE_COLS = (
    ["DEWP", "PRES", "RAIN", "WSPM", "wd_sin", "wd_cos", "u_wind", "v_wind",
     "temp_dewp_spread", "pm25_x_wspm"]
    + [f"PM2.5_lag_{l}" for l in PM25_LAGS]
    + [f"{v}_lag_{l}" for v in OTHER_POLLUTANTS for l in OTHER_LAGS]
    + ["pm25_diff_1", "pm25_diff_3",
       "pm25_roll_mean_3", "pm25_roll_std_3",
       "pm25_roll_mean_6", "pm25_roll_std_6",
       "pm25_roll_mean_24", "pm25_roll_std_24", "pm25_roll_max_24",
       "wspm_roll_mean_6", "dewp_roll_mean_6",
       "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
       "is_heating_season",
       "latitude", "longitude", "zone_encoded"]
)
TARGET_COLS = [f"y_{h}" for h in HORIZONS]
OBS_COLS = [f"y_{h}_obs" for h in HORIZONS]
ID_COLS = ["datetime", "station", "split", "is_imputed_PM2.5"]


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ----------------------------------------------------------------------------
# 1. ĐỌC DỮ LIỆU THÔ
# ----------------------------------------------------------------------------
def find_csvs(raw_dir):
    pat = os.path.join(raw_dir, "**", "PRSA_Data_*.csv")
    files = sorted(glob.glob(pat, recursive=True))
    if files:
        return files
    zips = sorted(glob.glob(os.path.join(raw_dir, "**", "*.zip"), recursive=True))
    for z in zips:
        tmp = tempfile.mkdtemp(prefix="prsa_")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(tmp)
        files = sorted(glob.glob(os.path.join(tmp, "**", "PRSA_Data_*.csv"), recursive=True))
        if files:
            return files
    raise FileNotFoundError(
        f"Không tìm thấy PRSA_Data_*.csv trong '{raw_dir}'. "
        "Hãy thêm dataset Beijing Multi-Site Air-Quality vào notebook (Add Input).")


def load_raw(raw_dir):
    files = find_csvs(raw_dir)
    raw = pd.concat([pd.read_csv(f, na_values=["NA"]) for f in files], ignore_index=True)
    raw["datetime"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    for v in CONT_VARS:
        raw[v] = pd.to_numeric(raw[v], errors="coerce")
    raw["station"] = raw["station"].astype(str)
    unknown = set(raw["station"].unique()) - set(STATIONS)
    if unknown:
        raise ValueError(f"Trạm không có trong STATIONS: {unknown}")
    raw["wd_deg"] = raw["wd"].map(WD_TO_DEG).astype(float)

    # đảm bảo trục thời gian liên tục 1h cho từng trạm
    full = pd.date_range(raw["datetime"].min(), raw["datetime"].max(), freq="h")
    parts = []
    for st, g in raw.groupby("station", sort=True):
        g = g.drop_duplicates("datetime").set_index("datetime").reindex(full)
        g["station"] = st
        g.index.name = "datetime"
        parts.append(g.reset_index()[["datetime", "station"] + CONT_VARS + ["wd_deg"]])
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------
# 2. ĐIỀN KHUYẾT LAI
# ----------------------------------------------------------------------------
def build_hist_tables(g):
    """Bảng trung bình lịch sử, CHỈ từ giá trị quan sát thật trong giai đoạn Train."""
    tr = g[g["datetime"] <= TRAIN_END]
    m = tr["datetime"].dt.month.to_numpy()
    d = tr["datetime"].dt.day.to_numpy()
    h = tr["datetime"].dt.hour.to_numpy()
    tables = {}
    for v in CONT_VARS:
        x = tr[v].to_numpy(float)
        ok = ~np.isnan(x)
        s = np.zeros((13, 32, 24))
        c = np.zeros((13, 32, 24))
        np.add.at(s, (m[ok], d[ok], h[ok]), x[ok])
        np.add.at(c, (m[ok], d[ok], h[ok]), 1.0)
        mdh = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        s2, c2 = s.sum(axis=1), c.sum(axis=1)
        mh = np.where(c2 > 0, s2 / np.maximum(c2, 1), np.nan)
        med = float(np.nanmedian(x)) if ok.any() else 0.0
        tables[v] = {"mdh": mdh, "mh": mh, "train_median": med}
    return tables


def _mix(vp, hist):
    """(v_prev + hist)/2 ; thiếu thì dùng cái còn lại."""
    if np.isnan(vp):
        return hist.copy()
    return np.where(np.isnan(hist), vp, (vp + hist) / 2.0)


def impute_series(x, month, day, hour, tab, threshold, causal_from):
    """
    Trả về (giá trị đã điền, kind) với kind: 0 = quan sát, 1 = khoảng ngắn, 2 = khoảng dài.
    causal_from: chỉ số dòng đầu tiên áp dụng quy tắc nhân quả (chỉ dùng quá khứ).
    Quy tắc nhân quả: dòng thứ k trong khoảng trống (đếm từ đầu khoảng trống):
        k <= threshold -> giữ giá trị hợp lệ liền trước (ffill)
        k >  threshold -> (v_prev + trung bình lịch sử) / 2
    """
    n = len(x)
    out = x.copy()
    kind = np.zeros(n, dtype=np.int8)
    nan = np.isnan(x)
    if not nan.any():
        return out, kind
    hist = tab["mdh"][month, day, hour]
    hist = np.where(np.isnan(hist), tab["mh"][month, hour], hist)

    pad = np.concatenate([[0], nan.astype(np.int8), [0]])
    dif = np.diff(pad)
    starts = np.where(dif == 1)[0]
    ends = np.where(dif == -1)[0]
    for s, e in zip(starts, ends):
        L = e - s
        vp = x[s - 1] if s > 0 else np.nan
        vn = x[e] if (e < n and not (s < causal_from <= e)) else np.nan
        h_run = hist[s:e]
        k = np.arange(1, L + 1)
        idx = np.arange(s, e)

        # --- quy tắc bài gốc (dùng độ dài TOÀN BỘ khoảng trống) ---
        if L <= threshold:
            if not np.isnan(vp) and not np.isnan(vn):
                vt = vp + (vn - vp) * k / (L + 1)
            elif not np.isnan(vp):
                vt = np.full(L, vp)
            elif not np.isnan(vn):
                vt = np.full(L, vn)
            else:
                vt = h_run.copy()
            kt = np.full(L, 1, dtype=np.int8)
        else:
            vt = _mix(vp, h_run)
            kt = np.full(L, 2, dtype=np.int8)

        caus = idx >= causal_from
        if caus.any():
            short_c = vp if not np.isnan(vp) else h_run
            vc = np.where(k <= threshold, short_c, _mix(vp, h_run))
            kc = np.where(k <= threshold, 1, 2).astype(np.int8)
            vt = np.where(caus, vc, vt)
            kt = np.where(caus, kc, kt)
        out[s:e] = vt
        kind[s:e] = kt
    return out, kind


def make_clean(raw, mode, threshold):
    """Điền khuyết cho toàn bộ trạm. Trả về (clean_df, hist_tables, thống kê)."""
    parts, all_tables, stats = [], {}, []
    for st, g in raw.groupby("station", sort=True):
        g = g.reset_index(drop=True)
        n = len(g)
        tabs = build_hist_tables(g)
        all_tables[st] = tabs
        month = g["datetime"].dt.month.to_numpy()
        day = g["datetime"].dt.day.to_numpy()
        hour = g["datetime"].dt.hour.to_numpy()
        causal_from = (int(np.searchsorted(g["datetime"].to_numpy(), VAL_START.to_datetime64()))
                       if mode == "causal" else n + 1)

        lat, lon, zone = STATIONS[st]
        out = {"datetime": g["datetime"], "station": st,
               "latitude": lat, "longitude": lon, "zone": zone}
        for v in CONT_VARS:
            x = g[v].to_numpy(float)
            filled, kind = impute_series(x, month, day, hour, tabs[v], threshold, causal_from)
            # phần còn thiếu (chuỗi trống hoàn toàn): ffill/bfill rồi median Train
            if np.isnan(filled).any():
                s = pd.Series(filled).ffill().bfill()
                filled = np.nan_to_num(s.to_numpy(), nan=tabs[v]["train_median"])
            out[v] = filled
            out[f"is_imputed_{v}"] = np.isnan(x)
            stats.append({"station": st, "var": v, "n": n, "missing": int(np.isnan(x).sum()),
                          "short_hours": int((kind == 1).sum()), "long_hours": int((kind == 2).sum())})
        wd = pd.Series(g["wd_deg"].to_numpy(float))
        out["is_imputed_wd"] = wd.isna().to_numpy()
        out["wd_deg"] = wd.ffill().bfill().fillna(0.0).to_numpy()
        parts.append(pd.DataFrame(out))
    clean = pd.concat(parts, ignore_index=True)
    return clean, all_tables, pd.DataFrame(stats)


# ----------------------------------------------------------------------------
# 3. TẠO ĐẶC TRƯNG (chỉ dùng thông tin <= t)
# ----------------------------------------------------------------------------
def assign_split(dt):
    sp = np.full(len(dt), "test", dtype=object)
    sp[dt <= VAL_END] = "val"
    sp[dt <= TRAIN_END] = "train"
    return sp


def build_features_station(st):
    st = st.reset_index(drop=True)
    dt = st["datetime"]
    pm = st["PM2.5"]
    f = {"datetime": dt, "station": st["station"].iloc[0]}

    rad = np.deg2rad(st["wd_deg"].to_numpy())
    wspm = st["WSPM"].to_numpy()
    f["DEWP"] = st["DEWP"].to_numpy()
    f["PRES"] = st["PRES"].to_numpy()
    f["RAIN"] = st["RAIN"].to_numpy()
    f["WSPM"] = wspm
    f["wd_sin"] = np.sin(rad)
    f["wd_cos"] = np.cos(rad)
    f["u_wind"] = -wspm * np.sin(rad)
    f["v_wind"] = -wspm * np.cos(rad)
    f["temp_dewp_spread"] = (st["TEMP"] - st["DEWP"]).to_numpy()
    f["pm25_x_wspm"] = pm.to_numpy() * wspm

    for l in PM25_LAGS:
        f[f"PM2.5_lag_{l}"] = pm.shift(l).to_numpy()
    for v in OTHER_POLLUTANTS:
        for l in OTHER_LAGS:
            f[f"{v}_lag_{l}"] = st[v].shift(l).to_numpy()
    f["pm25_diff_1"] = (pm - pm.shift(1)).to_numpy()
    f["pm25_diff_3"] = (pm - pm.shift(3)).to_numpy()
    for w in ROLL_WINDOWS:
        r = pm.rolling(w, min_periods=w)
        f[f"pm25_roll_mean_{w}"] = r.mean().to_numpy()
        if w in (3, 6, 24):
            f[f"pm25_roll_std_{w}"] = r.std().to_numpy()
    f["pm25_roll_max_24"] = pm.rolling(24, min_periods=24).max().to_numpy()
    f["wspm_roll_mean_6"] = st["WSPM"].rolling(6, min_periods=6).mean().to_numpy()
    f["dewp_roll_mean_6"] = st["DEWP"].rolling(6, min_periods=6).mean().to_numpy()

    hour = dt.dt.hour.to_numpy()
    month = dt.dt.month.to_numpy()
    dow = dt.dt.dayofweek.to_numpy()
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["month_sin"] = np.sin(2 * np.pi * month / 12)
    f["month_cos"] = np.cos(2 * np.pi * month / 12)
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    f["is_heating_season"] = np.isin(month, [11, 12, 1, 2, 3]).astype(np.float32)
    f["latitude"] = st["latitude"].iloc[0]
    f["longitude"] = st["longitude"].iloc[0]
    f["zone_encoded"] = float(ZONE_CODE[st["zone"].iloc[0]])

    imp = st["is_imputed_PM2.5"].astype(float)
    f["is_imputed_PM2.5"] = st["is_imputed_PM2.5"].to_numpy()
    for h in HORIZONS:
        f[f"y_{h}"] = pm.shift(-h).to_numpy()
        f[f"y_{h}_obs"] = (imp.shift(-h) == 0).to_numpy()
    return pd.DataFrame(f)


def build_features(clean):
    parts = [build_features_station(g) for _, g in clean.groupby("station", sort=True)]
    feats = pd.concat(parts, ignore_index=True)
    feats = feats.dropna(subset=FEATURE_COLS).reset_index(drop=True)  # bỏ 24h đầu mỗi trạm
    feats["split"] = assign_split(feats["datetime"])
    feats[FEATURE_COLS + TARGET_COLS] = feats[FEATURE_COLS + TARGET_COLS].astype(np.float32)
    return feats[ID_COLS + FEATURE_COLS + TARGET_COLS + OBS_COLS]


def fit_scalers(feats):
    tr = feats[feats["split"] == "train"]
    sc_all = RobustScaler().fit(tr[FEATURE_COLS])
    tr10 = tr[~tr["station"].isin(HOLDOUT_STATIONS)]
    sc_10 = RobustScaler().fit(tr10[FEATURE_COLS])
    return sc_all, sc_10


def get_xy(feats, split, h, observed_only=True):
    """
    Lấy (X, y) cho tầm dự báo h, có 'purge' ranh giới: dòng Train/Val mà t+h vượt
    ranh giới tập thì bị loại (tránh mục tiêu rơi sang tập sau).
    observed_only=True: chỉ giữ dòng mà PM2.5(t+h) là giá trị quan sát thật.
    """
    d = feats[feats["split"] == split]
    end = {"train": TRAIN_END, "val": VAL_END}.get(split)
    if end is not None:
        d = d[d["datetime"] + pd.Timedelta(hours=h) <= end]
    d = d[d[f"y_{h}"].notna()]
    if observed_only:
        d = d[d[f"y_{h}_obs"]]
    return d[FEATURE_COLS], d[f"y_{h}"], d


# ----------------------------------------------------------------------------
# 4. CHẠY TOÀN BỘ PIPELINE + KIỂM TRA CHẤT LƯỢNG
# ----------------------------------------------------------------------------
def run_pipeline(raw, mode, threshold=GAP_THRESHOLD):
    clean, tables, stats = make_clean(raw, mode, threshold)
    feats = build_features(clean)
    sc_all, sc_10 = fit_scalers(feats)
    return clean, feats, tables, stats, sc_all, sc_10


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_df(df, path_no_ext):
    try:
        p = path_no_ext + ".parquet"
        df.to_parquet(p, index=False)
    except Exception:  # thiếu pyarrow -> dùng pickle
        p = path_no_ext + ".pkl"
        df.to_pickle(p)
    return p


def qc_report(raw, clean, feats, stats):
    rep = {"checks": {}, "warnings": []}
    cont_nan = int(clean[CONT_VARS + ["wd_deg"]].isna().sum().sum())
    rep["checks"]["nan_after_imputation_clean"] = cont_nan
    rep["checks"]["nan_in_features"] = int(feats[FEATURE_COLS].isna().sum().sum())
    assert cont_nan == 0, "Còn NaN sau điền khuyết!"
    assert rep["checks"]["nan_in_features"] == 0, "Còn NaN trong đặc trưng!"

    # tỷ lệ thiếu theo biến
    miss = (stats.groupby("var")[["missing", "n"]].sum())
    miss["pct"] = 100 * miss["missing"] / miss["n"]
    rep["missing_pct"] = miss["pct"].round(2).to_dict()
    for v, exp in EXPECTED_MISSING_PCT.items():
        if abs(rep["missing_pct"][v] - exp) > 0.05:
            rep["warnings"].append(f"Tỷ lệ thiếu {v}: {rep['missing_pct'][v]} (EDA: {exp})")

    agg = stats.groupby("var")[["missing", "short_hours", "long_hours"]].sum()
    rep["imputed_hours"] = agg.to_dict(orient="index")

    # số dòng theo tập (trước khi bỏ 24h đầu) để so với EDA
    sp =pd.Series(assign_split(clean["datetime"])).value_counts().to_dict()
    rep["rows_clean_by_split"] = {k: int(v) for k, v in sp.items()}
    for k, v in EXPECTED_SPLIT_ROWS.items():
        if rep["rows_clean_by_split"].get(k) != v:
            rep["warnings"].append(f"Số dòng {k}: {rep['rows_clean_by_split'].get(k)} (EDA: {v})")
    rep["rows_features_by_split"] = {k: int(v) for k, v in feats["split"].value_counts().items()}

    # đối chiếu mục tiêu: y_h phải bằng PM2.5 tại t+h
    ck = clean.set_index(["station", "datetime"])["PM2.5"]
    samp = feats.sample(min(2000, len(feats)), random_state=RANDOM_SEED)
    for h in (1, 6, 24):
        tgt_time = samp["datetime"] + pd.Timedelta(hours=h)
        idx = pd.MultiIndex.from_arrays([samp["station"], tgt_time])
        ref = ck.reindex(idx).to_numpy(dtype=np.float32)
        y = samp[f"y_{h}"].to_numpy()
        ok = ~np.isnan(ref)
        assert np.allclose(ref[ok], y[ok]), f"Mục tiêu y_{h} lệch so với PM2.5(t+{h})"
    rep["checks"]["target_alignment"] = "OK"

    # tỷ lệ mục tiêu là giá trị quan sát thật
    for sp_name in ("train", "val", "test"):
        d = feats[(feats["split"] == sp_name) & feats["y_6"].notna()]
        rep.setdefault("target_observed_ratio_h6", {})[sp_name] = round(float(d["y_6_obs"].mean()), 4)
    return rep


def run_leakage_test(raw, mode, threshold, T0=pd.Timestamp("2016-10-15 00:00:00"), seed=0):
    """
    Làm hỏng toàn bộ dữ liệu SAU T0 (đổi giá trị, thêm NaN, xáo hướng gió),
    chạy lại pipeline; đặc trưng của các dòng có datetime <= T0 PHẢI giữ nguyên.
    """
    rng = np.random.default_rng(seed)
    m = (raw["datetime"] > T0).to_numpy()
    raw2 = raw.copy()
    for v in CONT_VARS:
        x = raw2[v].to_numpy(float).copy()
        x[m] = x[m] * rng.uniform(0.2, 4.0, m.sum()) + rng.normal(0, 5, m.sum())
        x[m & (rng.random(len(x)) < 0.10)] = np.nan
        raw2[v] = x
    wd = raw2["wd_deg"].to_numpy(float).copy()
    wd[m] = rng.choice(list(WD_TO_DEG.values()), m.sum())
    raw2["wd_deg"] = wd

    _, fa, _, _, sa_all, sa_10 = run_pipeline(raw, mode, threshold)
    _, fb, _, _, sb_all, sb_10 = run_pipeline(raw2, mode, threshold)

    ka = fa.set_index(["station", "datetime"])
    kb = fb.set_index(["station", "datetime"]).reindex(ka.index)
    past = ka.index.get_level_values("datetime") <= T0
    A = ka.loc[past, FEATURE_COLS].to_numpy(np.float64)
    B = kb.loc[past, FEATURE_COLS].to_numpy(np.float64)
    row_diff = ~np.all(np.isclose(A, B, rtol=1e-5, atol=1e-5, equal_nan=True), axis=1)

    # mục tiêu y_24 của các dòng có t+24 <= T0 cũng phải giữ nguyên
    past24 = ka.index.get_level_values("datetime") <= T0 - pd.Timedelta(hours=24)
    ty = np.allclose(ka.loc[past24, "y_24"].to_numpy(np.float64),
                     kb.loc[past24, "y_24"].to_numpy(np.float64), equal_nan=True)
    scaler_same = bool(np.allclose(sa_all.center_, sb_all.center_) and
                       np.allclose(sa_all.scale_, sb_all.scale_) and
                       np.allclose(sa_10.center_, sb_10.center_))
    return {"mode": mode, "T0": str(T0), "rows_checked": int(past.sum()),
            "rows_changed_by_future": int(row_diff.sum()),
            "targets_past_unchanged": bool(ty), "scalers_unchanged": scaler_same,
            "PASSED": bool(row_diff.sum() == 0 and ty and scaler_same)}


# ----------------------------------------------------------------------------
# 5. CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    default_raw = "/kaggle/input" if os.path.isdir("/kaggle/input") else "data/raw"
    default_out = "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"
    ap.add_argument("--raw-dir", default=default_raw)
    ap.add_argument("--out-dir", default=default_out)
    ap.add_argument("--mode", choices=["tsokov", "causal", "both"], default="both")
    ap.add_argument("--gap-threshold", type=int, default=GAP_THRESHOLD)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--leakage-test", action="store_true")
    args = ap.parse_args()
    set_seed(args.seed)

    proc = os.path.join(args.out_dir, "processed")
    mdir = os.path.join(args.out_dir, "models")
    os.makedirs(proc, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)

    t0 = time.time()
    raw = load_raw(args.raw_dir)
    print(f"Đã đọc {len(raw):,} dòng, {raw['station'].nunique()} trạm "
          f"({raw['datetime'].min()} -> {raw['datetime'].max()})")

    modes = ["tsokov", "causal"] if args.mode == "both" else [args.mode]
    summary = {"seed": args.seed, "gap_threshold": args.gap_threshold, "runs": {}}
    for mode in modes:
        print(f"\n=== MODE: {mode} ===")
        clean, feats, tables, stats, sc_all, sc_10 = run_pipeline(raw, mode, args.gap_threshold)
        rep = qc_report(raw, clean, feats, stats)

        p_clean = save_df(clean, os.path.join(proc, f"beijing_clean_{mode}"))
        p_feat = save_df(feats, os.path.join(proc, f"beijing_features_{mode}"))
        p_pre = os.path.join(mdir, f"preprocessing_{mode}.joblib")
        joblib.dump({
            "metadata": {"mode": mode, "random_seed": args.seed,
                         "gap_threshold_hours": args.gap_threshold,
                         "temporal_split": {"train": [str(TRAIN_START), str(TRAIN_END)],
                                            "val": [str(VAL_START), str(VAL_END)],
                                            "test": [str(TEST_START), str(raw["datetime"].max())]},
                         "spatial_holdout_stations": HOLDOUT_STATIONS},
            "scaler_all_stations": sc_all,
            "scaler_holdout10": sc_10,
            "hist_imputation_tables": tables,   # chỉ tính từ Train, theo từng trạm/biến
            "wd_to_deg_map": WD_TO_DEG,
            "feature_columns": FEATURE_COLS,
            "horizons": HORIZONS,
        }, p_pre, compress=3)
        rep["artifacts"] = {os.path.basename(p): {"sha256": sha256(p),
                                                  "size_mb": round(os.path.getsize(p) / 1e6, 1)}
                            for p in (p_clean, p_feat, p_pre)}
        summary["runs"][mode] = rep

        print("Dòng đặc trưng theo tập:", rep["rows_features_by_split"])
        print("Tỷ lệ thiếu (%):", rep["missing_pct"])
        print("Tỷ lệ mục tiêu h=6 là quan sát thật:", rep["target_observed_ratio_h6"])
        for w in rep["warnings"]:
            print("CẢNH BÁO:", w)
        for k, v in rep["artifacts"].items():
            print(f"  {k}: {v['size_mb']} MB  sha256={v['sha256'][:16]}…")

    if args.leakage_test:
        print("\n=== KIỂM THỬ RÒ RỈ (làm hỏng dữ liệu sau 2016-10-15) ===")
        summary["leakage_test"] = {}
        for mode in modes:
            res = run_leakage_test(raw, mode, args.gap_threshold)
            summary["leakage_test"][mode] = res
            print(mode, "->", res)

    out_json = os.path.join(args.out_dir, "qc_step2.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\nXong trong {time.time() - t0:.0f}s. Báo cáo QC: {out_json}")


if __name__ == "__main__":
    main()
