"""追加データ（もう 1 台の変圧器・15 分データ・気象）の特徴量。"""

import numpy as np
import pandas as pd

from ett_forecast.data import LOADS

# 要件: モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
GROUPS = ("other", "m15", "wxh", "wxf")


def simulate_forecast(weather: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """気象予報の誤差を模したノイズ（標準偏差 1、時間方向に相関あり）を作る。

    再解析値に誤差を加えて予報の代わりにする。気象庁の当時の予報との比較は
    scripts/compare_real_forecast.py で行う。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
        そうね。あと()書きを多用する文の書き方はしないで。
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
        反映する
    """
    rng = np.random.default_rng(seed)
    rho = 0.9
    e = rng.normal(size=(len(weather), 2)) * np.sqrt(1 - rho**2)
    for i in range(1, len(e)):
        e[i] += rho * e[i - 1]
    return pd.DataFrame(e, index=weather.index, columns=["temp", "solar"])


def add_noise(
    weather: pd.DataFrame, noise: pd.DataFrame, h: int, scale: float = 1.0
) -> pd.DataFrame:
    """予測先 h の予報値を作る。気温誤差は 1h 先で約 1℃、24h 先で 2℃。日射は 20-35%。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    out = weather.copy()
    out["temp"] += scale * noise["temp"] * (1 + h / 24)
    out["solar"] *= (1 + scale * noise["solar"] * (0.2 + 0.15 * h / 24)).clip(lower=0)
    return out


def other_features(own: pd.DataFrame, other: pd.DataFrame, h: int) -> dict[str, pd.Series]:
    """もう 1 台の油温の、起点までの動き（気象の代わり）。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    ot = other["OT"]
    x = {f"other_diff{lag}": ot - ot.shift(lag) for lag in (1, 3, 6, 24)}
    x["other_rel"] = ot - own["OT"]
    x["other_move_yesterday"] = ot.shift(24 - h) - ot.shift(24)
    return x


def m15_features(minute: pd.DataFrame, index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """15 分データから、直近 1 時間の油温の動きと平均負荷。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    ot = minute["OT"]
    x = {f"m15_ot_diff{15 * k}": (ot - ot.shift(k)).reindex(index) for k in (1, 2, 3)}
    x["m15_ot_mean_rel"] = (ot.rolling(4).mean() - ot).reindex(index)
    mean = minute[LOADS].rolling(4).mean().reindex(index)
    return x | {f"m15_{c}_mean": mean[c] for c in LOADS}


def weather_history(own: pd.DataFrame, weather: pd.DataFrame) -> dict[str, pd.Series]:
    """起点までの気象。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    w = weather.reindex(own.index)
    temp, solar = w["temp"], w["solar"]
    x = {f"wxh_temp_diff{lag}": temp - temp.shift(lag) for lag in (1, 3, 6, 24)}
    x["wxh_temp_rel"] = temp - own["OT"]
    x["wxh_temp_mean24_rel"] = temp.rolling(24).mean() - temp
    x["wxh_solar3"] = solar.rolling(3).mean()
    x["wxh_solar24"] = solar.rolling(24).mean()
    x["wxh_wind"], x["wxh_humidity"] = w["wind"], w["humidity"]
    return x


def weather_future(
    own: pd.DataFrame, weather: pd.DataFrame, forecast: pd.DataFrame, h: int
) -> dict[str, pd.Series]:
    """起点より後、予測対象時刻までの気象（forecast）と、実績との差。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    w, f = weather.reindex(own.index), forecast.reindex(own.index)
    at = f.shift(-h)
    path = f.rolling(h).mean().shift(-h)
    recent = f.rolling(min(h, 3)).mean().shift(-h)
    yesterday = w.shift(24 - h)
    return {
        "wxf_temp_move": at["temp"] - w["temp"],
        "wxf_temp_rel": at["temp"] - own["OT"],
        "wxf_temp_vs_yesterday": at["temp"] - yesterday["temp"],
        "wxf_temp_path": path["temp"] - w["temp"],
        "wxf_solar_at": at["solar"],
        "wxf_solar_recent": recent["solar"],
        "wxf_solar_path": path["solar"],
        "wxf_solar_vs_yesterday": recent["solar"]
        - w["solar"].rolling(min(h, 3)).mean().shift(24 - h),
        "wxf_wind_path": path["wind"],
        "wxf_wind_vs_yesterday": at["wind"] - yesterday["wind"],
    }


def build_extra(
    own: pd.DataFrame,
    other: pd.DataFrame,
    minute: pd.DataFrame,
    weather: pd.DataFrame,
    horizons: tuple[int, ...],
    noise_scale: float,
) -> pd.DataFrame:
    """全予測先の追加特徴量を縦に結合する。行は origin と h で識別する。

    noise_scale は将来の気象に加える予報誤差の倍率（0 なら完全に当たる予報）。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    noise = simulate_forecast(weather)
    parts = []
    shared = m15_features(minute, own.index) | weather_history(own, weather)
    for h in horizons:
        forecast = add_noise(weather, noise, h, noise_scale)
        x = shared | other_features(own, other, h) | weather_future(own, weather, forecast, h)
        part = pd.DataFrame(x, index=own.index).astype("float32")
        part["origin"], part["h"] = own.index, h
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
