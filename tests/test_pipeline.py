"""先読み（リーク）がないことを中心に確認するテスト。"""

import numpy as np
import pandas as pd
import pytest

from ett_forecast.data import LOADS, clean
from ett_forecast.evaluate import rolling_margin, split_fold
from ett_forecast.features import PLAN_PREFIX, build_all, build_horizon, feature_columns

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
REQ_CUT = 24 * 20


@pytest.fixture
def raw() -> pd.DataFrame:
    """乱数の 1 時間データ。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-01", periods=24 * 60, freq="h")
    return pd.DataFrame(rng.normal(10, 2, (len(idx), 7)), index=idx, columns=[*LOADS, "OT"])


@pytest.mark.parametrize("h", [1, 6, 24])
def test_features_do_not_see_future(raw: pd.DataFrame, h: int) -> None:
    """起点より後の OT は全特徴量に、負荷は plan 以外の特徴量に影響しない。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    changed = raw.copy()
    changed.iloc[REQ_CUT + 1 :] += 100
    a, b = (build_horizon(d, h).iloc[: REQ_CUT + 1] for d in (raw, changed))
    cols = feature_columns(a, use_plan=False)
    pd.testing.assert_frame_equal(a[cols], b[cols])
    base = ["persistence", "seasonal_naive", "daily_shape"]
    pd.testing.assert_frame_equal(a[base], b[base])

    ot_only = raw.copy()
    ot_only.iloc[REQ_CUT + 1 :, -1] += 100
    c = build_horizon(ot_only, h).iloc[: REQ_CUT + 1]
    cols = feature_columns(a, use_plan=True)
    pd.testing.assert_frame_equal(a[cols], c[cols])


@pytest.mark.parametrize("h", [1, 6, 24])
def test_plan_stops_at_target(raw: pd.DataFrame, h: int) -> None:
    """plan 特徴量は予測対象時刻までの負荷を使い、それより後は使わない。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    plan = raw.copy()
    plan.iloc[REQ_CUT + h + 1 :] += 100
    a = build_horizon(raw, h).iloc[REQ_CUT]
    b = build_horizon(raw, h, plan).iloc[REQ_CUT]
    cols = [c for c in a.index if c.startswith(PLAN_PREFIX)]
    np.testing.assert_allclose(a[cols].astype(float), b[cols].astype(float))
    assert a["plan_HUFL_at"] == pytest.approx(raw["HUFL"].iloc[REQ_CUT + h], rel=1e-5)


def test_fold_is_purged(raw: pd.DataFrame) -> None:
    """学習の実測時刻は、評価の起点より前に収まる。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    train, test = split_fold(build_all(raw), pd.Timestamp("2017-02-01"), None)
    assert train["target"].max() < test["origin"].min()


def test_clean_rules(raw: pd.DataFrame) -> None:
    """31 日と固着値は欠損になり、負荷 0 の停止区間は残る。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    raw.iloc[100:150, 0] = 5.0
    raw.iloc[200:260, :6] = 0.0
    df = clean(raw)
    assert df.loc["2017-01-31"].isna().all().all()
    assert df["HUFL"].iloc[100:123].notna().all() and df["HUFL"].iloc[123:150].isna().all()
    assert (df[LOADS].iloc[200:260] == 0).all().all()


def test_margin_uses_only_past(raw: pd.DataFrame) -> None:
    """余裕の計算は、対象月以降の実測に影響されない。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    frame = build_all(raw)
    months = pd.DatetimeIndex(["2017-02-01"])
    before = rolling_margin(frame, "persistence", months)
    frame.loc[frame["target"] >= months[0], "actual"] += 100
    pd.testing.assert_series_equal(before, rolling_margin(frame, "persistence", months))
