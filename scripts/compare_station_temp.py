"""気温を再解析値から観測所の実測値に替えたときの、誤差と余裕の変化を調べる。

観測所は推定した設置場所に近い合肥で、データは NOAA の Global Hourly (ISD) を使う。
熱モデルを組み合わせる前の構成で比べる。
"""

import argparse
import io
import urllib.request
from pathlib import Path

import pandas as pd
from compare_features import load_frames, pick_columns, run_fold
from joblib import Parallel, delayed

from ett_forecast.evaluate import TEST_MONTHS, block_bootstrap_diff, rolling_margin, split_fold
from ett_forecast.extra import GROUPS

# 要件: もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
STATION = "58321099999"  # 合肥
URL = (
    "https://www.ncei.noaa.gov/access/services/data/v1?dataset=global-hourly"
    f"&stations={STATION}&startDate=2016-06-20&endDate=2018-06-30&dataTypes=TMP&format=csv"
)
STATION_CSV = Path("data/external/station_temp_hefei.csv")
HORIZONS = (6, 24)
MONTHS = pd.date_range("2017-08-01", "2018-06-01", freq="MS")
KINDS = {"ETTh1": ("ridge", "lgbm"), "ETTh2": ("lgbm",)}


def fetch_station() -> pd.Series:
    """観測所の気温を取得し、中国時間の 1 時間平均にする。取得済みなら読むだけ。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    if not STATION_CSV.exists():
        with urllib.request.urlopen(URL, timeout=180) as r:
            raw = pd.read_csv(io.BytesIO(r.read()), usecols=["DATE", "TMP"])
        value = raw["TMP"].str.split(",", expand=True)
        temp = pd.to_numeric(value[0]) / 10
        ok = (temp < 90) & value[1].isin(list("01459"))
        temp.index = pd.to_datetime(raw["DATE"]) + pd.Timedelta(hours=8)
        hourly = temp[ok.to_numpy()].resample("h").mean().round(2)
        hourly.rename("temp").rename_axis("date").to_csv(STATION_CSV)
    return pd.read_csv(STATION_CSV, parse_dates=["date"]).set_index("date")["temp"]


def replace_temp(weather: pd.DataFrame, station: pd.Series) -> pd.DataFrame:
    """気温を観測値に替える。観測のない時刻は、前後の差で再解析値を補正する。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    out = weather.copy()
    gap = station.reindex(weather.index) - weather["temp"]
    out["temp"] += gap.interpolate(limit=6).fillna(0)
    return out


def predict(name: str, frame: pd.DataFrame, workers: int) -> pd.Series:
    """毎月学習し直して予測する。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    cols = pick_columns(frame, GROUPS)
    parts = Parallel(n_jobs=workers, prefer="threads")(
        delayed(run_fold)(*split_fold(frame, m, None), cols, kind)
        for kind in KINDS[name]
        for m in MONTHS
    )
    return pd.concat(parts).groupby(level=0).mean()


def summarize(p: pd.DataFrame) -> pd.DataFrame:
    """予測先と月ごとに、誤差・余裕・余裕に収まった割合をまとめる。

    要件:
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
    """
    rows = []
    for source in ("reanalysis", "station"):
        margin = rolling_margin(p, source, TEST_MONTHS)
        t = p[margin.notna()]
        error = t["actual"] - t[source]
        x = pd.DataFrame({"mae": error.abs(), "bias": error, "margin": margin[t.index]})
        x["coverage"] = error <= margin[t.index]
        month = t["origin"].dt.strftime("%Y-%m")
        for label, key in (("all", month.where(month.isna(), "all")), ("month", month)):
            g = x.groupby([t["h"], key.rename("period")]).mean().reset_index()
            rows.append(g if label == "month" else g.assign(period="all"))
        rows[-1] = rows[-1].assign(source=source)
        rows[-2] = rows[-2].assign(source=source)
    return pd.concat(rows)[["source", "h", "period", "mae", "bias", "margin", "coverage"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    station = fetch_station()
    for name in args.dataset:
        weather = pd.read_csv(
            Path("data/external") / f"weather_{name}.csv", parse_dates=["date"]
        ).set_index("date")
        gap = (station.reindex(weather.index) - weather["temp"]).resample("D").mean()
        gap["2017-12":"2018-02"].rename("station_minus_reanalysis").to_csv(
            Path("outputs/results") / f"{name}_station_gap.csv"
        )
        replaced = replace_temp(weather, station)
        frame = load_frames(name, HORIZONS, [1.0])[1.0]
        swapped = load_frames(name, HORIZONS, [1.0], replaced)[1.0]
        p = frame[["origin", "target", "h", "actual"]].copy()
        p["reanalysis"] = predict(name, frame, args.workers)
        p["station"] = predict(name, swapped, args.workers)
        p = p.dropna()
        table = summarize(p)
        table.to_csv(Path("outputs/results") / f"{name}_station_temp.csv", index=False)
        print(f"\n== {name}\n{table.round(3).to_string()}")
        test = p[p["origin"] >= TEST_MONTHS[0]]
        for h, g in test.groupby("h"):
            new, old = ((g["actual"] - g[c]).abs() for c in ("station", "reanalysis"))
            diff = block_bootstrap_diff(new, old, g["origin"])
            print(h, "h MAE の差と 95% 区間", [round(float(v), 3) for v in diff])
