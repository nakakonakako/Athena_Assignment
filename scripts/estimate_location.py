"""油温と気温の相関から、変圧器の設置地域を推定する（学習期間のデータだけを使う）。

気温は NASA POWER（MERRA-2、日平均、約 0.5 度格子）。
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from ett_forecast.data import clean, load_raw

# 要件: モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
URL = (
    "https://power.larc.nasa.gov/api/temporal/daily/regional?parameters=T2M&community=RE"
    "&latitude-min={lat}&latitude-max={lat2}&longitude-min={lon}&longitude-max={lon2}"
    "&start={start}&end={end}&format=JSON"
)
TILES = list(product((20, 30, 40), (95, 105, 115, 125)))
PERIODS = [("20160701", "20161231"), ("20170101", "20170630")]


def fetch_tile(args: tuple[tuple[int, int], tuple[str, str]]) -> list[dict]:
    """緯度経度 10 度四方の日平均気温を取得する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    (lat, lon), (start, end) = args
    url = URL.format(lat=lat, lat2=lat + 9.5, lon=lon, lon2=lon + 9.5, start=start, end=end)
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)["features"]


def anomaly(x: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """15 日移動平均を引き、季節変化による見かけの相関を除く。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    return x - x.rolling(15, center=True, min_periods=8).mean()


if __name__ == "__main__":
    cells: dict[tuple[float, float], dict[str, float]] = {}
    with ThreadPoolExecutor(4) as pool:
        for features in pool.map(fetch_tile, product(TILES, PERIODS)):
            for f in features:
                lon, lat = f["geometry"]["coordinates"][:2]
                cells.setdefault((lat, lon), {}).update(f["properties"]["parameter"]["T2M"])
    temp = pd.DataFrame(cells)
    temp.index = pd.to_datetime(temp.index, format="%Y%m%d")
    temp = temp.mask(temp == -999).sort_index()
    for name in ("ETTh1", "ETTh2"):
        ot = clean(load_raw(Path("data") / f"{name}.csv"))["OT"].loc[:"2017-06-30"]
        ot = ot.resample("D").mean()
        if name == "ETTh1":  # 停止区間は負荷の影響が大きいので除く
            ot = ot.drop(pd.date_range("2016-12-05", "2016-12-08"))
        corr = anomaly(temp).reindex(ot.index).corrwith(anomaly(ot))
        print(name, corr.sort_values(ascending=False).head(5).round(3).to_dict())
