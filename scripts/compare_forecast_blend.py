"""気象庁の予報を過去の気象で補正した気温を使うと、油温の予測が良くなるかを調べる。

own は過去の気象だけから、blend は過去の気象と気象庁の 1 日前の予報から、先の気温を予測する。
熱モデルを組み合わせる前の構成で比べる。
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from compare_features import load_frames, pick_columns
from compare_real_forecast import HORIZONS, MONTHS, compare, predict, real_frame
from joblib import Parallel, delayed

from ett_forecast import extra
from ett_forecast.data import load_external
from ett_forecast.evaluate import TEST_MONTHS, rolling_margin

# 要件: それか実際の気温を使って気象予報をするためだけの学習モデルをまた別に作るとか？そういうことはできるの？
# 要件: その自作モデルで24時間先くらいまでは入力として使うとかそういう混ぜ方はできないの？
# 要件: まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
TEMP_HORIZONS = (1, 3, 6, 12, 24)
TEMP_MONTHS = pd.date_range("2017-01-01", "2018-06-01", freq="MS")


def temp_model() -> lgb.LGBMRegressor:
    """今からの気温の変化を予測するモデル。

    要件:
        それか実際の気温を使って気象予報をするためだけの学習モデルをまた別に作るとか？そういうことはできるの？
    """
    return lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.5,
        random_state=0,
        verbose=-1,
        n_jobs=3,
    )


def temp_inputs(
    weather: pd.DataFrame, forecast: pd.DataFrame, h: int, use_forecast: bool
) -> pd.DataFrame:
    """起点までの気象と、必要なら気象庁の予報とその最近の外れから入力を作る。

    要件:
        それか実際の気温を使って気象予報をするためだけの学習モデルをまた別に作るとか？そういうことはできるの？
        その自作モデルで24時間先くらいまでは入力として使うとかそういう混ぜ方はできないの？
    """
    temp = weather["temp"]
    x = {}
    for c in ("temp", "humidity", "wind", "solar"):
        x[c] = weather[c]
        for lag in (1, 3, 6, 12, 24):
            x[f"{c}_diff{lag}"] = weather[c] - weather[c].shift(lag)
    x["temp_mean24_rel"] = temp.rolling(24).mean() - temp
    x["temp_yesterday"] = temp.shift(24 - h) - temp
    if use_forecast:
        miss = forecast["temp_day1"] - temp
        x["fcst_temp"] = forecast["temp_day1"].shift(-h) - temp
        for c in ("cloud", "humidity", "wind"):
            x[f"fcst_{c}"] = forecast[f"{c}_day1"].shift(-h)
        x["fcst_miss"] = miss
        x["fcst_miss_mean24"] = miss.rolling(24).mean()
        x["fcst_miss_yesterday"] = miss.shift(24 - h)
    out = pd.DataFrame(x)
    out["hour"], out["dayofyear"] = out.index.hour, out.index.day_of_year
    return out


def predict_temp(
    weather: pd.DataFrame, forecast: pd.DataFrame, h: int, use_forecast: bool
) -> pd.Series:
    """h 時間先の気温を予測する。毎月、その時点までの実績だけで学習し直す。

    油温モデルの学習にも使うため、2016 年分は学習に使っていない週への予測で埋める。

    要件:
        それか実際の気温を使って気象予報をするためだけの学習モデルをまた別に作るとか？そういうことはできるの？
        その自作モデルで24時間先くらいまでは入力として使うとかそういう混ぜ方はできないの？
    """
    x = temp_inputs(weather, forecast, h, use_forecast)
    y = weather["temp"].shift(-h) - weather["temp"]
    target = x.index + pd.Timedelta(hours=h)
    ok = y.notna() & x["temp_yesterday"].notna()
    out = pd.Series(np.nan, index=x.index)
    first = ok & (target < TEMP_MONTHS[0])
    fold = x.index.day_of_year // 7 % 5
    for k in range(5):
        train, test = first & (fold != k), first & (fold == k)
        out[test] = temp_model().fit(x[train], y[train]).predict(x[test])
    for m in TEMP_MONTHS:
        train = ok & (target < m)
        test = ok & (x.index >= m) & (x.index < m + pd.offsets.MonthBegin(1))
        out[test] = temp_model().fit(x[train], y[train]).predict(x[test])
    return out + weather["temp"]


def swap_temp(frame: pd.DataFrame, weather: pd.DataFrame, temps: dict) -> pd.DataFrame:
    """油温モデルの入力のうち、先の気温に関する特徴量を差し替える。

    要件:
        その自作モデルで24時間先くらいまでは入力として使うとかそういう混ぜ方はできないの？
    """
    # 予測対象時刻までの平均気温は作り直せないため外す
    out = frame.drop(columns="wxf_temp_path")
    temp = weather["temp"]
    for h in HORIZONS:
        rows = out.index[out["h"] == h]
        origin = out.loc[rows, "origin"]
        ahead = temps[h].reindex(origin).to_numpy()
        new = {
            "wxf_temp_move": ahead - temp.reindex(origin).to_numpy(),
            "wxf_temp_rel": ahead - out.loc[rows, "persistence"].to_numpy(),
            "wxf_temp_vs_yesterday": ahead - temp.shift(24 - h).reindex(origin).to_numpy(),
        }
        for c, v in new.items():
            out.loc[rows, c] = v.astype("float32")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = Path("outputs/results")
    for name in args.dataset:
        weather, forecast = load_external(name), load_external(name, "forecast")
        jobs = [(h, use) for h in TEMP_HORIZONS for use in (False, True)]
        done = Parallel(n_jobs=args.workers, prefer="threads")(
            delayed(predict_temp)(weather, forecast, h, use) for h, use in jobs
        )
        temps = dict(zip(jobs, done, strict=True))
        rows = []
        for h in TEMP_HORIZONS:
            actual = weather["temp"].shift(-h)["2017-11-01":"2018-06-25"]
            jma = forecast["temp_day1"].shift(-h)
            cands = {"own": temps[h, False], "jma_day1": jma, "blend": temps[h, True]}
            rows.append({"h": h} | {k: (v - actual).std() for k, v in cands.items()})

        base = load_frames(name, HORIZONS, [1.0])[1.0]
        frames = {"jma": real_frame(base, name, 1)}
        for label, use in (("own", False), ("blend", True)):
            frames[label] = swap_temp(frames["jma"], weather, {h: temps[h, use] for h in HORIZONS})
        runs = {k: (f, f, pick_columns(f, extra.GROUPS)) for k, f in frames.items()}
        meta = base[["origin", "target", "h", "actual", "persistence"]]
        p = meta.join(predict(name, runs, MONTHS, args.workers), how="inner").dropna()
        margins = pd.DataFrame({c: rolling_margin(p, c, TEST_MONTHS) for c in runs})
        for key, t in {
            "blend_temp_error": pd.DataFrame(rows),
            "blend": compare(p[p["origin"] >= TEST_MONTHS[0]], "jma", margins),
        }.items():
            t.to_csv(out / f"{name}_{key}.csv", index=False)
            print(f"\n== {name} {key}\n{t.round(3).to_string()}")
