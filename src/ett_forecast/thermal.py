"""負荷が油温に与える影響を、熱モデルで気象や通電の影響と分けて推定する。

油温は「駆動要因を時定数 tau で平滑化したもの」の和で動くと考える。
駆動要因は、銅損（皮相負荷の 2 乗）、通電（無負荷損）、気温、日射。
変化量どうしで推定するので、ゆっくりした水準のずれの影響を受けにくい。
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ett_forecast.data import LOADS

# 要件: 負荷応答も改善する
LOAD_POWER = 2
TAU_LOAD = 9.0
TAU_ENERGIZED = 4.0
TAU_WEATHER = 2.0
FIT_HORIZONS = (3, 6, 12, 24)
LOAD_TERMS = ["loss_H", "loss_M", "loss_L"]


def smooth(x: pd.DataFrame | pd.Series, tau: float) -> pd.DataFrame | pd.Series:
    """時定数 tau [h] の 1 次遅れ。過去と現在の値だけを使う。

    要件:
        負荷応答も改善する
    """
    return x.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean()


def load_drivers(
    loads: pd.DataFrame, power: float = LOAD_POWER, tau: float = TAU_LOAD
) -> pd.DataFrame:
    """負荷による発熱と通電状態を平滑化して返す。欠損は直前の値で補う。

    負荷 6 列がすべて 0 の時刻は、電源が切れているとみなす。

    要件:
        負荷応答も改善する
    """
    x = loads[LOADS].ffill()
    loss = pd.DataFrame({f"loss_{s}": np.hypot(x[f"{s}UFL"], x[f"{s}ULL"]) ** power for s in "HML"})
    out = smooth(loss, tau)
    out["energized"] = smooth((x != 0).any(axis=1).astype(float), TAU_ENERGIZED)
    return out


def fit_table(
    df: pd.DataFrame, weather: pd.DataFrame, power: float = LOAD_POWER, tau: float = TAU_LOAD
) -> pd.DataFrame:
    """推定に使う「駆動要因の変化量」と「油温の変化量 y」の表を作る。

    要件:
        負荷応答も改善する
    """
    w = smooth(weather[["temp", "solar"]], TAU_WEATHER).reindex(df.index)
    x = pd.concat([load_drivers(df, power, tau), w], axis=1)
    parts = []
    for h in FIT_HORIZONS:
        part = x.shift(-h) - x
        part["y"] = df["OT"].shift(-h) - df["OT"]
        part["target"] = df.index + pd.Timedelta(hours=h)
        parts.append(part)
    return pd.concat(parts).dropna()


def fit_effects(table: pd.DataFrame) -> pd.Series:
    """各要因の係数を、非負の最小二乗で推定する（発熱が増えて油温が下がることはない）。

    要件:
        負荷応答も改善する
    """
    x = table.drop(columns=["y", "target"])
    scale = x.std().replace(0, 1)
    coef, _ = nnls((x / scale).to_numpy(), table["y"].to_numpy())
    return pd.Series(coef, index=x.columns) / scale


def load_effect(actual: pd.DataFrame, plan: pd.DataFrame, coef: pd.Series, h: int) -> pd.Series:
    """計画負荷と通電状態によって、起点から h 時間後までに油温が何℃動くか。

    起点までの状態は実績 actual、起点より後は plan から計算する。

    要件:
        負荷応答も改善する
    """
    terms = [*LOAD_TERMS, "energized"]
    state = load_drivers(actual)[terms]
    planned = load_drivers(plan)[terms]
    tau = pd.Series({**dict.fromkeys(LOAD_TERMS, TAU_LOAD), "energized": TAU_ENERGIZED})
    # 1 次遅れなので、起点の状態の差は exp(-h/tau) で減衰する
    at_target = planned.shift(-h) + (state - planned) * np.exp(-h / tau)
    return ((at_target - state) * coef[terms]).sum(axis=1, min_count=len(terms))
