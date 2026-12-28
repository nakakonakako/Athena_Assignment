"""今後の改善の候補を、検証期間（2017-03〜10）だけで比べる。

候補は、モデルの組み合わせ、負荷の入力の整理、気象項目の追加。
熱モデルを組み合わせる前の構成で比べる。
"""

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from compare_features import DEV_MONTHS, load_frames, pick_columns
from fetch_weather import LOCATIONS, URL
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ett_forecast.data import load_external
from ett_forecast.evaluate import block_bootstrap_diff, split_fold
from ett_forecast.extra import GROUPS
from ett_forecast.features import PLAN_PREFIX
from ett_forecast.models import make_lgbm, make_model

# 要件: じゃあ今は他に何がこの油温に影響を与えるデータなのか考えるっていう部分なのか、それともあるデータから更にモデルのアンサンブルとか前処理を使って更に精度を上げるのかどっちだと思う？検討してみて
HORIZONS = (1, 3, 6, 12, 24)
SCORE_MONTHS = DEV_MONTHS[2:]  # 最初の 2 か月は、組み合わせの重みを決めるためだけに使う
EXTRA_WEATHER = [
    "precipitation",
    "cloud_cover",
    "dew_point_2m",
    "soil_temperature_0_to_7cm",
    "surface_pressure",
    "direct_radiation",
]
MEMBERS = ["ridge", "lgbm", "lgbm_shallow", "lgbm_l2", "extra_trees", "mlp"]


def read_extra_weather(name: str) -> pd.DataFrame:
    """雨・雲などの追加の気象項目（ERA5）を読む。保存済みでなければ取得する。

    要件:
        じゃあ今は他に何がこの油温に影響を与えるデータなのか考えるっていう部分なのか、それともあるデータから更にモデルのアンサンブルとか前処理を使って更に精度を上げるのかどっちだと思う？検討してみて
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    path = Path("data/external") / f"weather_extra_{name}.csv"
    if not path.exists():
        lat, lon = LOCATIONS[name]
        query = {
            "latitude": lat,
            "longitude": lon,
            "start_date": "2016-06-24",
            "end_date": "2018-06-28",
            "hourly": ",".join(EXTRA_WEATHER),
            "models": "era5",
            "timezone": "Asia/Shanghai",
        }
        with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(query)}", timeout=120) as r:
            df = pd.DataFrame(json.load(r)["hourly"]).rename(columns={"time": "date"})
        if df.isna().any().any():
            raise ValueError("気象データに欠損があります")
        df.to_csv(path, index=False)
    return load_external(name, "weather_extra")


def extra_weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """追加の気象項目の特徴量。予報が完全に当たる前提で、将来の値をそのまま使う。

    要件:
        じゃあ今は他に何がこの油温に影響を与えるデータなのか考えるっていう部分なのか、それともあるデータから更にモデルのアンサンブルとか前処理を使って更に精度を上げるのかどっちだと思う？検討してみて
    """
    parts = []
    for h in HORIZONS:
        at = weather.shift(-h)
        blocks = {
            "at": at,
            "path": weather.rolling(h).mean().shift(-h),
            "move": at - weather,
            "vs_yesterday": at - weather.shift(24 - h),
        }
        part = pd.concat([b.add_prefix(f"x_{k}_") for k, b in blocks.items()], axis=1)
        parts.append(part.astype("float32").assign(origin=weather.index, h=h))
    return pd.concat(parts, ignore_index=True)


def without_raw_loads(cols: list[str]) -> list[str]:
    """有効・無効負荷の列を外し、負荷は皮相負荷だけを残す。

    要件:
        これって相関高い値同士は邪魔になるとかそういう前処理はしなくていいの？全部使っていい？
    """
    return [c for c in cols if not re.match(r"(m15_)?[HML]U(F|L)L_", c)]


def fit_members(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """組み合わせに使う 6 種類のモデルを学習・予測する。

    要件:
        じゃあ今は他に何がこの油温に影響を与えるデータなのか考えるっていう部分なのか、それともあるデータから更にモデルのアンサンブルとか前処理を使って更に精度を上げるのかどっちだと思う？検討してみて
    """
    models = {
        "ridge": make_model("ridge"),
        "lgbm": make_lgbm(),
        "lgbm_shallow": make_lgbm().set_params(num_leaves=8, n_estimators=800, learning_rate=0.03),
        "lgbm_l2": make_lgbm().set_params(objective="l2"),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesRegressor(
                100, min_samples_leaf=8, max_features=0.25, n_jobs=4, random_state=0
            ),
        ),
        "mlp": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1.0,
                early_stopping=True,
                max_iter=60,
                random_state=0,
            ),
        ),
    }
    x, y = train[cols], train["y"]
    preds = {k: m.fit(x, y).predict(test[cols]) for k, m in models.items()}
    return pd.DataFrame(preds, index=test.index).clip(-30, 30)


def run_month(
    noisy: pd.DataFrame, perfect: pd.DataFrame, month: pd.Timestamp, cols: list[str]
) -> pd.DataFrame:
    """1 か月分について、全候補の変化量 ΔOT を予測する。

    要件:
        じゃあ今は他に何がこの油温に影響を与えるデータなのか考えるっていう部分なのか、それともあるデータから更にモデルのアンサンブルとか前処理を使って更に精度を上げるのかどっちだと思う？検討してみて
        これって相関高い値同士は邪魔になるとかそういう前処理はしなくていいの？全部使っていい？
    """
    train, test = split_fold(noisy, month, None)
    out = fit_members(train, test, cols)
    no_plan = [c for c in cols if not c.startswith(PLAN_PREFIX)]
    extra = [c for c in perfect if c.startswith("x_")]
    variants = {
        "loads_all": (noisy, no_plan),
        "loads_apparent": (noisy, without_raw_loads(no_plan)),
        "perfect": (perfect, cols),
        "perfect_extra": (perfect, cols + extra),
    }
    for label, (frame, use) in variants.items():
        a, b = frame.loc[train.index], frame.loc[test.index]
        out[label] = np.mean(
            [make_model(k).fit(a[use], a["y"]).predict(b[use]) for k in ("ridge", "lgbm")], axis=0
        )
    return out


def combine(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """予測先ごとに 1 手法を選ぶ今の方式と、重みつきの組み合わせを作る。

    重みは、その月より前に実測が得られた予測だけから決める。
    今の方式の選択は、本番と同じく検証期間全体の成績で行う。

    要件:
        じゃあ今は他に何がこの油温に影響を与えるデータなのか考えるっていう部分なのか、それともあるデータから更にモデルのアンサンブルとか前処理を使って更に精度を上げるのかどっちだと思う？検討してみて
    """
    out = preds.copy()
    out["mean"] = out[["ridge", "lgbm"]].mean(axis=1)
    scored = meta["origin"] >= SCORE_MONTHS[0]
    for h in HORIZONS:
        rows = meta["h"] == h
        err = out.loc[rows & scored, ["ridge", "lgbm", "mean"]].sub(meta["y"], axis=0).abs()
        out.loc[rows, "selected"] = out.loc[rows, err.mean().idxmin()]
        for m in SCORE_MONTHS:
            past = rows & (meta["target"] < m)
            now = rows & (meta["origin"].dt.to_period("M") == m.to_period("M"))
            weight, _ = nnls(out.loc[past, MEMBERS].to_numpy(), meta.loc[past, "y"].to_numpy())
            out.loc[now, "stacked"] = out.loc[now, MEMBERS].to_numpy() @ weight
    return out[scored]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for name in args.dataset:
        frames = load_frames(name, HORIZONS, [0.0, 1.0])
        noisy = frames[1.0]
        extra = extra_weather_features(read_extra_weather(name))
        perfect = frames[0.0].merge(extra, on=["origin", "h"], how="left", validate="1:1")
        cols = pick_columns(noisy, GROUPS)
        preds = pd.concat(
            Parallel(n_jobs=args.workers, prefer="threads")(
                delayed(run_month)(noisy, perfect, m, cols) for m in DEV_MONTHS
            )
        )
        preds = combine(preds, noisy.loc[preds.index])
        meta = noisy.loc[preds.index]
        err = preds.sub(meta["y"], axis=0).abs()
        rows = []
        for a, b in [
            ("stacked", "selected"),
            ("loads_apparent", "loads_all"),
            ("perfect_extra", "perfect"),
        ]:
            diff = block_bootstrap_diff(err[a], err[b], meta["origin"])
            rows.append((a, b, err[a].mean(), err[b].mean(), *(np.array(diff) / err[b].mean())))
        table = pd.DataFrame(rows, columns=["a", "b", "mae_a", "mae_b", "diff_ratio", "lo", "hi"])
        table.to_csv(Path("outputs/results") / f"{name}_improvements.csv", index=False)
        print(f"\n== {name}\n{table.round(3).to_string()}")
