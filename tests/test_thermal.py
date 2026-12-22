"""熱モデルのテスト。"""

import numpy as np
import pandas as pd
import pytest

from ett_forecast.data import LOADS
from ett_forecast.thermal import (
    TAU_WEATHER,
    fit_effects,
    fit_table,
    load_drivers,
    load_effect,
    smooth,
)

# 要件: 負荷応答も改善する
TRUE = {"loss_H": 0.05, "energized": 12.0, "temp": 0.6, "solar": 0.004}


@pytest.fixture
def simulated() -> tuple[pd.DataFrame, pd.DataFrame]:
    """正解の係数がわかっている人工データ（停止区間とゆっくりした水準のずれを含む）。

    要件:
        負荷応答も改善する
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-01", periods=24 * 200, freq="h")
    hour = idx.hour.to_numpy()
    weather = pd.DataFrame(
        {
            "temp": 15 + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 1, len(idx)),
            "solar": 600 * np.clip(np.sin(2 * np.pi * (hour - 6) / 24), 0, None),
        },
        index=idx,
    )
    df = pd.DataFrame(0.0, index=idx, columns=[*LOADS, "OT"])
    df["HUFL"] = 10 + rng.normal(0, 3, len(idx))
    df.iloc[2000:2060, :6] = 0.0
    x = pd.concat([load_drivers(df), smooth(weather, TAU_WEATHER)], axis=1)
    df["OT"] = sum(x[k] * v for k, v in TRUE.items()) + np.linspace(0, -8, len(idx))
    df["OT"] += rng.normal(0, 0.3, len(idx))
    return df, weather


def test_recovers_known_effects(simulated: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """負荷・通電・気温の効果を、互いに混同せずに復元する。

    要件:
        負荷応答も改善する
    """
    coef = fit_effects(fit_table(*simulated))
    for k, v in TRUE.items():
        assert coef[k] == pytest.approx(v, rel=0.1), k


def test_load_effect_direction_and_timing(simulated: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """負荷を増やすと油温は上がり、予測対象より後の負荷は影響しない。

    要件:
        負荷応答も改善する
    """
    df, weather = simulated
    coef = fit_effects(fit_table(df, weather))
    i, h = 1000, 6

    def effect(plan: pd.DataFrame) -> float:
        return load_effect(df, plan, coef, h).iloc[i]

    base = effect(df)
    more, later = df.copy(), df.copy()
    more.iloc[i + 1 : i + h + 1, :6] *= 1.2
    later.iloc[i + h + 1 :, :6] *= 5
    assert effect(more) > base
    assert effect(later) == pytest.approx(base)
    # 起点より前の計画を変えても、実績の状態が使われるので結果は同じ
    earlier = df.copy()
    earlier.iloc[: i + 1, :6] *= 3
    assert effect(earlier) == pytest.approx(base)
