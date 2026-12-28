"""模擬した予報の誤差を当時の予報と比べ、当時の予報で学習・評価した結果を確かめる。

熱モデルを組み合わせる前の構成で比べる。予報には日射がないため、雲量で代用する。
"""

import argparse
from pathlib import Path

import pandas as pd
from compare_features import DEV_MONTHS, load_frames, pick_columns
from joblib import Parallel, delayed

from ett_forecast import extra
from ett_forecast.evaluate import TEST_MONTHS, block_bootstrap_diff, rolling_margin, split_fold
from ett_forecast.models import make_model

# 要件: そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
HORIZONS = (6, 24)
MONTHS = pd.date_range("2017-08-01", "2018-06-01", freq="MS")
KINDS = {"ETTh1": ("ridge", "lgbm"), "ETTh2": ("lgbm",)}


def read(name: str, kind: str) -> pd.DataFrame:
    """data/external/ の時間別データを読む。

    要件:
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    path = Path("data/external") / f"{kind}_{name}.csv"
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def forecast_error(name: str) -> pd.DataFrame:
    """気温の予報の外れ方を、モデルに使っている気温との差で調べる。

    要件:
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    weather, forecast = read(name, "weather"), read(name, "forecast")
    rows = []
    for c in ("temp_latest", "temp_day1", "temp_day2"):
        e = forecast[c] - weather["temp"]
        rows.append((c, e.mean(), e.std(), e.abs().mean(), e.autocorr(1)))
    return pd.DataFrame(rows, columns=["forecast", "bias", "sd", "mae", "autocorr_1h"])


def real_frame(base: pd.DataFrame, name: str, day: int) -> pd.DataFrame:
    """予測対象時刻までの気象の特徴量を、day 日前までに出た予報で作り直す。

    要件:
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    weather, f = read(name, "weather"), read(name, "forecast")
    used = weather.copy()
    for c in ("temp", "wind"):
        used[c] = f[f"{c}_day{day}"]
    own = pd.DataFrame({"OT": base.drop_duplicates("origin").set_index("origin")["persistence"]})
    own = own.reindex(weather.index)
    out = base.drop(columns=[c for c in base if c.startswith("wxf_")])
    parts = []
    for h in HORIZONS:
        x = pd.DataFrame(extra.weather_future(own, weather, used, h)).astype("float32")
        x = x.drop(columns=[c for c in x if c.startswith("wxf_solar")])
        cloud, humidity = f[f"cloud_day{day}"], f[f"humidity_day{day}"]
        x["wxf_cloud_at"] = cloud.shift(-h)
        x["wxf_cloud_recent"] = cloud.rolling(6).mean().shift(-h)
        x["wxf_humidity_at"] = humidity.shift(-h)
        parts.append(x.assign(origin=x.index, h=h))
    merged = out.merge(pd.concat(parts), on=["origin", "h"], how="left", validate="1:1")
    return merged.set_index(base.index)


def fit_predict(
    name: str, train_on: pd.DataFrame, test_on: pd.DataFrame, cols: list[str], month: pd.Timestamp
) -> pd.Series:
    """1 か月分を予測する。学習と評価で、別の気象を渡せる。

    要件:
        あと14ページなんだけど、なんで気象に対して学習でも誤差足すんだっけ？学習は誤差なしでいいんじゃないの？
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    train, _ = split_fold(train_on, month, None)
    _, test = split_fold(test_on, month, None)
    preds = [make_model(k).fit(train[cols], train["y"]).predict(test[cols]) for k in KINDS[name]]
    return pd.Series(sum(preds) / len(preds), index=test.index) + test["persistence"]


def predict(name: str, runs: dict, months: pd.DatetimeIndex, workers: int) -> pd.DataFrame:
    """runs の各構成を、毎月学習し直しながら予測する。

    要件:
        あと14ページなんだけど、なんで気象に対して学習でも誤差足すんだっけ？学習は誤差なしでいいんじゃないの？
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    jobs = [(k, m) for k in runs for m in months]
    parts = Parallel(n_jobs=workers, prefer="threads")(
        delayed(fit_predict)(name, *runs[k], m) for k, m in jobs
    )
    return pd.DataFrame(
        {k: pd.concat([p for (j, _), p in zip(jobs, parts, strict=True) if j == k]) for k in runs}
    )


def compare(p: pd.DataFrame, base: str, margins: pd.DataFrame | None = None) -> pd.DataFrame:
    """構成ごとの MAE と、base に対する差の割合をまとめる。

    要件:
        あと14ページなんだけど、なんで気象に対して学習でも誤差足すんだっけ？学習は誤差なしでいいんじゃないの？
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    meta = ["origin", "target", "h", "actual", "persistence"]
    rows = []
    for h, g in p.groupby("h"):
        old = (g["actual"] - g[base]).abs()
        for c in [c for c in p if c not in meta]:
            e = g["actual"] - g[c]
            diff = [v / old.mean() for v in block_bootstrap_diff(e.abs(), old, g["origin"])]
            row = {"h": h, "run": c, "mae": e.abs().mean()}
            row |= dict(zip(("diff_ratio", "lo", "hi"), diff, strict=True))
            if margins is not None:
                inside = e <= margins.loc[g.index, c]
                row |= {"margin": margins.loc[g.index, c].mean(), "coverage": inside.mean()}
                row["coverage_2018-01"] = inside[
                    g["origin"].dt.strftime("%Y-%m") == "2018-01"
                ].mean()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = Path("outputs/results")
    for name in args.dataset:
        frames = load_frames(name, HORIZONS, [0.0, 1.0])
        noisy, clean = frames[1.0], frames[0.0]
        cols = pick_columns(noisy, extra.GROUPS)
        meta = noisy[["origin", "target", "h", "actual", "persistence"]]

        runs = {"noisy_training": (noisy, noisy, cols), "clean_training": (clean, noisy, cols)}
        p = meta.join(predict(name, runs, DEV_MONTHS[2:], args.workers), how="inner").dropna()
        training = compare(p, "noisy_training")

        runs = {"simulated": (noisy, noisy, cols)}
        for day in (1, 2):
            real = real_frame(noisy, name, day)
            runs[f"real_day{day}"] = (real, real, pick_columns(real, extra.GROUPS))
        no_forecast = [c for c in cols if not c.startswith("wxf_")]
        runs["no_forecast"] = (noisy, noisy, no_forecast)
        p = meta.join(predict(name, runs, MONTHS, args.workers), how="inner").dropna()
        margins = pd.DataFrame({c: rolling_margin(p, c, TEST_MONTHS) for c in runs})
        real = compare(p[p["origin"] >= TEST_MONTHS[0]], "simulated", margins)

        for key, t in {
            "forecast_error": forecast_error(name),
            "training_noise": training,
            "real_forecast": real,
        }.items():
            t.to_csv(out / f"{name}_{key}.csv", index=False)
            print(f"\n== {name} {key}\n{t.round(3).to_string()}")
