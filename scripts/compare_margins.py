"""余裕の決め方を比べる。compare_surge.py が保存した予測を使う。

方法は検証期間（2017-05〜10）で選び、最終モデルのテスト期間の予測で確かめる。
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from compare_features import load_frames

from ett_forecast.evaluate import TEST_MONTHS, rolling_margin

# 要件: もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
HORIZONS = (6, 24)
MONTHS = pd.date_range("2017-05-01", "2018-06-01", freq="MS")
LEVEL = 0.95
WEATHER = [
    "wxf_temp_move",
    "wxf_temp_vs_yesterday",
    "wxf_solar_at",
    "wxf_solar_recent",
    "wxf_solar_vs_yesterday",
    "wxf_wind_path",
    "wxh_humidity",
    "wxh_temp_diff24",
    "wxh_solar24",
]
INPUTS = [*WEATHER, "hour", "change", "risk"]
METHODS = ["recent60", "all_past", "difficulty60", "difficulty_all"]


def miss_size_model() -> lgb.LGBMRegressor:
    """外れの大きさの見込みを出すモデル。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    return lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.04,
        num_leaves=7,
        min_child_samples=100,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.6,
        random_state=0,
        verbose=-1,
        n_jobs=4,
    )


def difficulty_margin(g: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """予測の難しさに応じた余裕を、月初までの外れだけから決める。

    外れの大きさの見込みに倍率を掛けて余裕とする。倍率は、過去の外れの 95% が収まる値。
    過去分の見込みは、学習に使っていない週に対して出したものを使う。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    past = g[g["target"] < month]
    now = g[(g["origin"] >= month) & (g["origin"] < month + pd.offsets.MonthBegin(1))]
    size = past["error"].abs()
    fold = past["origin"].dt.day_of_year // 7 % 4
    expected = pd.Series(np.nan, index=past.index)
    for k in range(4):
        model = miss_size_model().fit(past.loc[fold != k, INPUTS], size[fold != k])
        expected[fold == k] = model.predict(past.loc[fold == k, INPUTS])
    floor = size.quantile(0.3)
    ratio = past["error"] / expected.clip(lower=floor)
    recent = past["origin"] >= month - pd.Timedelta(days=60)
    unit = miss_size_model().fit(past[INPUTS], size).predict(now[INPUTS]).clip(min=floor)
    return pd.DataFrame(
        {
            "difficulty60": unit * ratio[recent].quantile(LEVEL),
            "difficulty_all": unit * ratio.quantile(LEVEL),
        },
        index=now.index,
    )


def summarize(p: pd.DataFrame, error: pd.Series) -> pd.DataFrame:
    """余裕の平均、余裕に収まった割合、分位点損失をまとめる。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    month = p["origin"].dt.strftime("%Y-%m")
    rows = []
    for h in HORIZONS:
        k = p["h"] == h
        for m in METHODS:
            over = error[k] - p.loc[k, m]
            loss = np.where(over > 0, LEVEL * over, (LEVEL - 1) * over).mean()
            by_month = (over <= 0).groupby(month[k]).mean()
            rows.append((h, m, p.loc[k, m].mean(), (over <= 0).mean(), loss, *by_month))
    cols = ["h", "method", "margin", "coverage", "pinball", *sorted(month.unique())]
    return pd.DataFrame(rows, columns=cols)


if __name__ == "__main__":
    for name in ("ETTh1", "ETTh2"):
        p = pd.read_parquet(Path("outputs/predictions") / f"{name}_surge.parquet")
        p = p[p["h"].isin(HORIZONS) & p["actual"].notna()]
        frame = load_frames(name, HORIZONS, [1.0])[1.0]
        p = p.merge(frame[["origin", "h", *WEATHER]], on=["origin", "h"], how="left")
        p["error"] = p["actual"] - p["usual"]
        p["hour"] = p["target"].dt.hour
        p["change"] = p["usual"] - p["seasonal_naive"]
        p["recent60"] = rolling_margin(p, "usual", MONTHS)
        p["all_past"] = rolling_margin(p, "usual", MONTHS, days=9999)
        parts = [difficulty_margin(g, m) for _, g in p.groupby("h") for m in MONTHS]
        p = p.join(pd.concat(parts)).dropna(subset=METHODS)
        valid = p[p["origin"] < TEST_MONTHS[0]]
        final = pd.read_parquet(Path("outputs/predictions") / f"{name}_thermal.parquet")
        test = p[p["origin"] >= TEST_MONTHS[0]].merge(
            final[["origin", "h", "pred_thermal"]], on=["origin", "h"]
        )
        for period, t, error in (
            ("validation", valid, valid["error"]),
            ("test", test, test["actual"] - test["pred_thermal"]),
        ):
            table = summarize(t, error)
            table.to_csv(Path("outputs/results") / f"{name}_margins_{period}.csv", index=False)
            print(f"\n== {name} {period}\n{table.round(3).to_string()}")
