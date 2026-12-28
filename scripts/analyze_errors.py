"""最終モデルの外れを、上振れと下振れに分けて調べる。

上振れは実測が予測より高い場合、下振れは低い場合。
"""

from pathlib import Path

import pandas as pd

from ett_forecast.data import clean, load_external, load_raw
from ett_forecast.evaluate import TEST_MONTHS

# 要件: あと別に上振れだけじゃなくて実際の油温が下振れてる方も徹底的になんで起きてるのか分析してみてほしい。どっちの方が傾向として回数多いとか
THRESHOLDS = (3, 4, 5, 6)
LARGE_MISS = {"ETTh1": 2.5, "ETTh2": 4.0}
RAINY_DAY_MM = 2.0


def read_weather(name: str) -> pd.DataFrame:
    """気温と雨を読む。

    要件:
        あと別に上振れだけじゃなくて実際の油温が下振れてる方も徹底的になんで起きてるのか分析してみてほしい。どっちの方が傾向として回数多いとか
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    parts = [load_external(name), load_external(name, "weather_extra")]
    return pd.concat(parts, axis=1)[["temp", "precipitation"]]


def count_misses(test: pd.DataFrame) -> pd.DataFrame:
    """予測先と外れの大きさごとに、上振れと下振れの時刻数を数える。

    要件:
        あと別に上振れだけじゃなくて実際の油温が下振れてる方も徹底的になんで起きてるのか分析してみてほしい。どっちの方が傾向として回数多いとか
    """
    rows = []
    for h in (1, 6, 12, 24):
        e = test.loc[test["h"] == h, "error"]
        for limit in THRESHOLDS:
            rows.append((h, limit, len(e), e.mean(), (e > limit).sum(), (e < -limit).sum()))
    return pd.DataFrame(rows, columns=["h", "limit", "n", "bias", "above", "below"])


def daily_misses(test: pd.DataFrame, weather: pd.DataFrame, limit: float) -> pd.DataFrame:
    """24 時間先の予測で大きく外れた日の割合を、雨の日とそれ以外で比べる。

    要件:
        あと別に上振れだけじゃなくて実際の油温が下振れてる方も徹底的になんで起きてるのか分析してみてほしい。どっちの方が傾向として回数多いとか
    """
    e = test[test["h"] == 24].set_index("target")["error"]
    daily = e.groupby(e.index.floor("D")).agg(["max", "min"])
    rain = weather["precipitation"].resample("D").sum().reindex(daily.index)
    days = pd.DataFrame({"above": daily["max"] > limit, "below": daily["min"] < -limit})
    out = days.groupby((rain >= RAINY_DAY_MM).map({True: "rainy", False: "other"})).agg(
        ["mean", "sum", "size"]
    )
    out.columns = ["_".join(c) for c in out.columns]
    return out.rename_axis("day").reset_index()


if __name__ == "__main__":
    out = Path("outputs/results")
    for name, limit in LARGE_MISS.items():
        test = pd.read_parquet(Path("outputs/predictions") / f"{name}_thermal.parquet")
        test = test[test["origin"] >= TEST_MONTHS[0]].copy()
        test["error"] = test["actual"] - test["pred_thermal"]
        weather = read_weather(name)
        ot = clean(load_raw(Path("data") / f"{name}.csv"))["OT"]
        level = pd.DataFrame({"oil": ot, "air": weather["temp"].reindex(ot.index)}).dropna()
        level = level.resample("MS").mean()
        level["oil_minus_air"] = level["oil"] - level["air"]
        level.index = level.index.strftime("%Y-%m")
        tables = {
            "miss_counts": count_misses(test),
            "miss_rain": daily_misses(test, weather, limit),
            "oil_air_level": level.rename_axis("month").reset_index(),
        }
        for key, t in tables.items():
            t.to_csv(out / f"{name}_{key}.csv", index=False)
            print(f"\n== {name} {key}\n{t.round(2).to_string()}")
