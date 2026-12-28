"""追加データの効果を、検証期間（2017-01〜10）だけで比べる。"""

import argparse
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from ett_forecast.data import clean, load_external, load_raw
from ett_forecast.evaluate import split_fold
from ett_forecast.extra import GROUPS, build_extra
from ett_forecast.features import build_all, feature_columns
from ett_forecast.models import make_model

# 要件: モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
DEV_MONTHS = pd.date_range("2017-01-01", "2017-10-01", freq="MS")
DEV_H = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24)
BANDS = [(1, 1), (2, 3), (4, 6), (7, 12), (13, 24)]
SETS = {
    "base": (),
    "+other": ("other",),
    "+m15": ("m15",),
    "+other+m15": ("other", "m15"),
    "+weather_hist": ("wxh",),
    "+weather_fcst": ("wxh", "wxf"),
    "+all": GROUPS,
}


def read_minute(path: Path) -> pd.DataFrame:
    """15 分データを読み、補完値の 31 日を欠損にする。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    df.loc[df.index.day == 31] = float("nan")
    return df


def load_frames(
    name: str,
    horizons: tuple[int, ...],
    scales: list[float],
    weather: pd.DataFrame | None = None,
) -> dict:
    """基本特徴量と追加特徴量を結合する。weather を渡すと、保存済みの気象の代わりに使う。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
        もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    data = {k: clean(load_raw(Path("data") / f"{k}.csv")) for k in ("ETTh1", "ETTh2")}
    other = data["ETTh2" if name == "ETTh1" else "ETTh1"]
    minute = read_minute(Path("data") / f"{name.replace('h', 'm')}.csv")
    if weather is None:
        weather = load_external(name)
    base = build_all(data[name])
    base = base[base["h"].isin(horizons)]
    out = {}
    for n in scales:
        extra = build_extra(data[name], other, minute, weather, horizons, n)
        out[n] = base.merge(extra, on=["origin", "h"], how="left", validate="1:1")
    return out


def pick_columns(frame: pd.DataFrame, groups: tuple[str, ...]) -> list[str]:
    """指定したグループの追加特徴量と、基本特徴量の列名を返す。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    cols = feature_columns(frame, use_plan=True)
    dropped = tuple(f"{g}_" for g in GROUPS if g not in groups)
    return [c for c in cols if not c.startswith(dropped)] if dropped else cols


def run_fold(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], kind: str) -> pd.Series:
    """1 か月分を学習・予測する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    model = make_model(kind).fit(train[cols], train["y"])
    return pd.Series(model.predict(test[cols]), index=test.index) + test["persistence"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in args.dataset:
        frames = load_frames(name, DEV_H, [0.0, 1.0])
        jobs = [
            (label + suffix, kind, scale, pick_columns(frames[scale], groups), m)
            for label, groups in SETS.items()
            for scale, suffix in ((0.0, ""), (1.0, " (noisy)"))
            if not scale or "wxf" in groups
            for kind in ("lgbm", "ridge")
            for m in DEV_MONTHS
        ]
        preds = Parallel(n_jobs=args.workers, prefer="threads")(
            delayed(run_fold)(*split_fold(frames[n], m, None), cols, kind)
            for _, kind, n, cols, m in jobs
        )
        frame = frames[0.0]
        result: dict[str, list[pd.Series]] = {}
        for (label, kind, *_), p in zip(jobs, preds, strict=True):
            result.setdefault(f"{label}|{kind}", []).append(p)
        table = pd.DataFrame({k: pd.concat(v) for k, v in result.items()})
        for c in [c for c in table if c.endswith("|ridge")]:
            table[c.replace("|ridge", "|mean")] = (table[c] + table[c.replace("ridge", "lgbm")]) / 2
        meta = frame.loc[table.index]
        err = table.rsub(meta["actual"], axis=0).abs()
        band = meta["h"].map({h: f"{lo}-{hi}h" for lo, hi in BANDS for h in range(lo, hi + 1)})
        score = err.groupby(band).mean().T[[f"{lo}-{hi}h" for lo, hi in BANDS]]
        score["all"] = err.mean()
        score["all(07-10)"] = err[meta["origin"] >= "2017-07-01"].mean()
        out = Path("outputs/results")
        score.to_csv(out / f"{name}_feature_comparison.csv")
        print(f"\n== {name}\n{score.sort_index().round(3).to_string()}")
