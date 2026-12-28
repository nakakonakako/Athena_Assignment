"""当時の気象予報（気象庁）を Open-Meteo から取得し、data/external/ に保存する。

列名の day1・day2 は、対象時刻の 1 日前・2 日前までに出た予報であることを示す。
"""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from fetch_weather import LOCATIONS

# 要件: そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLES = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind",
    "cloud_cover": "cloud",
}
START, END = pd.Timestamp("2016-06-24"), pd.Timestamp("2018-06-28")


def fetch_period(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """1 地点・1 期間の予報を、中国標準時で取得する。

    要件:
        そうね確かにその予報における誤差を私たちが勝手に設定してるのは気になるな。実際今わかってる地方の気温予報のデータセットは見つからなかったの？調査してみて
    """
    names = {f"{k}_previous_day{d}": f"{v}_day{d}" for k, v in VARIABLES.items() for d in (1, 2)}
    names["temperature_2m"] = "temp_latest"
    query = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{start:%Y-%m-%d}",
        "end_date": f"{end:%Y-%m-%d}",
        "hourly": ",".join(names),
        "models": "jma_seamless",
        "timezone": "Asia/Shanghai",
    }
    with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(query)}", timeout=120) as r:
        hourly = json.load(r)["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "date", **names}).set_index("date")
    if df.isna().any().any():
        raise ValueError("予報データに欠損があります")
    return df


if __name__ == "__main__":
    for name, (lat, lon) in LOCATIONS.items():
        parts = []
        # 一度に全期間を頼むと時間切れになるため、3 か月ずつ取得する
        for start in pd.date_range(START, END, freq=pd.DateOffset(months=3)):
            end = min(start + pd.DateOffset(months=3) - pd.Timedelta(days=1), END)
            parts.append(fetch_period(lat, lon, start, end))
            time.sleep(1)
        out = pd.concat(parts)
        out.to_csv(Path("data/external") / f"forecast_{name}.csv")
        print(name, out.shape)
