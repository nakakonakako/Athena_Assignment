"""推定した地域の気象（ERA5 再解析）を Open-Meteo から取得し、data/external/ に保存する。"""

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
VARIABLES = {
    "temperature_2m": "temp",
    "shortwave_radiation": "solar",
    "wind_speed_10m": "wind",
    "relative_humidity_2m": "humidity",
}


def fetch(lat: float, lon: float) -> pd.DataFrame:
    """1 地点の時間別データを、中国標準時で取得する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    query = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2016-06-24",
        "end_date": "2018-06-28",
        "hourly": ",".join(VARIABLES),
        "models": "era5",
        "timezone": "Asia/Shanghai",
    }
    with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(query)}", timeout=120) as r:
        hourly = json.load(r)["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "date", **VARIABLES})
    if df.isna().any().any():
        raise ValueError("気象データに欠損があります")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/external"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon) in LOCATIONS.items():
        weather = fetch(lat, lon)
        weather.to_csv(args.out_dir / f"weather_{name}.csv", index=False)
        print(name, weather.shape)
