"""予測起点 t と予測先 h の組ごとに特徴量を作る。"""

import numpy as np
import pandas as pd

from ett_forecast.data import LOADS

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
HORIZONS = tuple(range(1, 25))
PLAN_PREFIX = "plan_"


def _add_apparent(loads: pd.DataFrame) -> pd.DataFrame:
    """有効・無効負荷から皮相負荷を加える（発熱は電流の大きさに依存するため）。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    out = loads[LOADS].copy()
    for s in "HML":
        out[f"{s}S"] = np.hypot(out[f"{s}UFL"], out[f"{s}ULL"])
    return out


def build_horizon(df: pd.DataFrame, h: int, plan: pd.DataFrame | None = None) -> pd.DataFrame:
    """予測先 h (1-24) の特徴量・目的変数・ベースライン予測を作る。

    ``plan`` は計画負荷。省略時は README の前提どおり実測負荷を計画値とみなす。
    ``plan_`` で始まる列だけが t より後の負荷を使う。OT は t 以前の値だけを使う。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    if not 1 <= h <= 24:
        raise ValueError("h は 1 から 24 で指定してください")
    ot = df["OT"]
    hist = _add_apparent(df)
    future = hist if plan is None else _add_apparent(plan)
    target_time = df.index + pd.Timedelta(hours=h)

    x: dict[str, object] = {"h": np.full(len(df), h), "ot_now": ot}
    for lag in (1, 2, 3, 6, 12, 24):
        x[f"ot_diff{lag}"] = ot - ot.shift(lag)
    x["ot_mean24_rel"] = ot.rolling(24, min_periods=12).mean() - ot
    same_hour = pd.concat([ot.shift(24 * k - h) for k in range(1, 8)], axis=1)
    x["ot_same_hour1_rel"] = same_hour.iloc[:, 0] - ot
    x["ot_same_hour7_rel"] = same_hour.mean(axis=1) - ot
    # 1 日前に同じ時間帯で OT がどれだけ動いたか
    x["ot_move_yesterday"] = ot.shift(24 - h) - ot.shift(24)

    x["hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)
    x["doy_sin"] = np.sin(2 * np.pi * target_time.day_of_year / 365.25)
    x["doy_cos"] = np.cos(2 * np.pi * target_time.day_of_year / 365.25)
    x["weekend"] = (target_time.day_of_week >= 5).astype(float)

    window = min(h, 6)
    for c in hist.columns:
        now, past = hist[c], hist[c].rolling(24, min_periods=12).mean()
        x[f"{c}_now"] = now
        x[f"{c}_mean6"] = now.rolling(6, min_periods=3).mean()
        x[f"{c}_mean24"] = past
        at_target = future[c].shift(-h)
        x[f"{PLAN_PREFIX}{c}_at"] = at_target
        x[f"{PLAN_PREFIX}{c}_recent"] = future[c].rolling(window, min_periods=1).mean().shift(-h)
        x[f"{PLAN_PREFIX}{c}_path_rel"] = (
            future[c].rolling(h, min_periods=1).mean().shift(-h) - past
        )
        x[f"{PLAN_PREFIX}{c}_vs_yesterday"] = at_target - now.shift(24 - h)

    out = pd.DataFrame(x, index=df.index).astype("float32")
    actual = ot.shift(-h)
    out["y"] = actual - ot
    out["actual"] = actual
    out["persistence"] = ot
    out["seasonal_naive"] = ot.shift(24 - h)
    out["daily_shape"] = ot + out["ot_move_yesterday"]
    out["origin"] = df.index
    out["target"] = target_time
    return out


def build_all(df: pd.DataFrame, plan: pd.DataFrame | None = None) -> pd.DataFrame:
    """全予測先を縦に結合し、全ベースラインが計算できる組だけを残す。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    out = pd.concat([build_horizon(df, h, plan) for h in HORIZONS], ignore_index=True)
    needed = ["actual", "persistence", "seasonal_naive", "daily_shape"]
    return out.dropna(subset=needed).reset_index(drop=True)


META = ["y", "actual", "persistence", "seasonal_naive", "daily_shape", "origin", "target"]


def feature_columns(frame: pd.DataFrame, use_plan: bool) -> list[str]:
    """モデルに渡す列名を返す。use_plan=False では未来の負荷を除く。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    cols = [c for c in frame.columns if c not in META and not c.startswith("pred_")]
    return cols if use_plan else [c for c in cols if not c.startswith(PLAN_PREFIX)]
