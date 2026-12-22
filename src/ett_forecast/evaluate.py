"""ローリング評価と、運用上の余裕の計算。"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from ett_forecast.features import feature_columns
from ett_forecast.models import make_model

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
VAL_MONTHS = pd.date_range("2017-07-01", "2017-10-01", freq="MS")
TEST_MONTHS = pd.date_range("2017-11-01", "2018-06-01", freq="MS")


def split_fold(
    frame: pd.DataFrame, start: pd.Timestamp, window_days: int | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """月初 start に再学習する想定で分割する。

    学習は「実測が start より前に得られている」組だけ、評価は起点がその月に入る組とする。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    train = frame["target"] < start
    if window_days is not None:
        train &= frame["origin"] >= start - pd.Timedelta(days=window_days)
    test = (frame["origin"] >= start) & (frame["origin"] < start + pd.offsets.MonthBegin(1))
    return frame[train], frame[test]


def rolling_predict(
    frame: pd.DataFrame,
    months: pd.DatetimeIndex,
    kind: str,
    use_plan: bool,
    window_days: int | None,
    on_fold: Callable[[object, pd.DataFrame, list[str]], None] | None = None,
) -> pd.Series:
    """毎月再学習しながら OT を予測する。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    cols = feature_columns(frame, use_plan)
    preds = []
    for start in months:
        train, test = split_fold(frame, start, window_days)
        model = make_model(kind).fit(train[cols], train["y"])
        preds.append(pd.Series(model.predict(test[cols]), index=test.index) + test["persistence"])
        if on_fold is not None:
            on_fold(model, test, cols)
    return pd.concat(preds)


def block_bootstrap_diff(
    err_a: pd.Series, err_b: pd.Series, origin: pd.Series, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """絶対誤差の差 (a - b) の平均と 95% 区間を、週単位のブートストラップで求める。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    week = origin.dt.to_period("W")
    grouped = (err_a - err_b).groupby(week)
    total, count = grouped.sum().to_numpy(), grouped.size().to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(total), (n_boot, len(total)))
    boot = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return total.sum() / count.sum(), *np.quantile(boot, [0.025, 0.975])


def rolling_margin(
    frame: pd.DataFrame, col: str, months: pd.DatetimeIndex, level: float = 0.95, days: int = 60
) -> pd.Series:
    """予測に上乗せする余裕を、直近 days 日の上振れ誤差の分位点から決める。

    各月の月初までに実測が得られた誤差だけを使う。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    resid = frame["actual"] - frame[col]
    out = pd.Series(np.nan, index=frame.index)
    for start in months:
        past = (frame["target"] < start) & (frame["origin"] >= start - pd.Timedelta(days=days))
        q = resid[past].groupby(frame.loc[past, "h"]).quantile(level)
        now = (frame["origin"] >= start) & (frame["origin"] < start + pd.offsets.MonthBegin(1))
        out[now] = frame.loc[now, "h"].map(q)
    return out
