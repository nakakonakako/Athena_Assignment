"""推定した地域の気象（ERA5-Land・ERA5 再解析）を Open-Meteo から取得し、data/external/ に保存する。"""

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

# 要件: モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
URL = "https://archive-api.open-meteo.com/v1/archive"
# 設置場所は非公開。scripts/estimate_location.py で学習期間の油温から推定した地点
LOCATIONS = {"ETTh1": (32.0, 116.0), "ETTh2": (32.0, 117.5)}
# 要件: スライドを作る
# ERA5 の気温には数時間ごとの段差があるため、気温と湿度は格子の細かい ERA5-Land を使う
VARIABLES = {
    "era5_land": {"temperature_2m": "temp", "relative_humidity_2m": "humidity"},
    "era5": {"shortwave_radiation": "solar", "wind_speed_10m": "wind"},
}


def fetch_model(lat: float, lon: float, model: str) -> pd.DataFrame:
    """1 地点・1 種類の再解析の時間別データを、中国標準時で取得する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
        スライドを作る
    """
    names = VARIABLES[model]
    query = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2016-06-24",
        "end_date": "2018-06-28",
        "hourly": ",".join(names),
        "models": model,
        "timezone": "Asia/Shanghai",
    }
    with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(query)}", timeout=120) as r:
        hourly = json.load(r)["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "date", **names})
    if df.isna().any().any():
        raise ValueError("気象データに欠損があります")
    return df.set_index("date")


def fetch(lat: float, lon: float) -> pd.DataFrame:
    """1 地点の気温・湿度・日射・風をまとめて返す。

    要件:
        スライドを作る
    """
    parts = [fetch_model(lat, lon, model) for model in VARIABLES]
    return pd.concat(parts, axis=1)[["temp", "solar", "wind", "humidity"]].reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/external"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon) in LOCATIONS.items():
        weather = fetch(lat, lon)
        weather.to_csv(args.out_dir / f"weather_{name}.csv", index=False)
        print(name, weather.shape)
