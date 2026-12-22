"""全候補モデルのローリング予測を並列に計算し、outputs/predictions/ に保存する。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ett_forecast.data import LOADS, clean, load_raw
from ett_forecast.evaluate import TEST_MONTHS, VAL_MONTHS, split_fold
from ett_forecast.features import build_all, feature_columns
from ett_forecast.models import make_model

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
WINDOWS = {"all": None, "180d": 180}
LOAD_SCALES = [0.8, 0.9, 1.1, 1.2]
KEEP = ["origin", "target", "h", "actual", "persistence", "seasonal_naive", "daily_shape"]


def make_plans(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """計画負荷だけを変えた入力を作る。

    noise1pct: 計画と実測の差 (1%) を模したノイズ。scale_x: 計画負荷を一律 x 倍。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    rng = np.random.default_rng(0)
    plans = {f"scale_{s}": df[LOADS] * s for s in LOAD_SCALES}
    plans["noise1pct"] = df[LOADS] * (1 + rng.normal(0, 0.01, (len(df), len(LOADS))))
    return plans


def run_fold(
    train: pd.DataFrame, tests: dict[str, pd.DataFrame], kind: str, window: str, use_plan: bool
) -> pd.DataFrame:
    """1 か月分を学習・予測する。列名は「負荷|学習期間|モデル」。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    cols = feature_columns(train, use_plan)
    model = make_model(kind).fit(train[cols], train["y"])
    name = f"{'plan' if use_plan else 'hist'}|{window}|{kind}"
    out = {
        name if alt == "base" else f"{name}|{alt}": model.predict(test[cols]) + test["persistence"]
        for alt, test in tests.items()
        if alt == "base" or use_plan
    }
    return pd.DataFrame(out).astype("float32")


def run(name: str, data_dir: Path, out_dir: Path, n_workers: int) -> None:
    """1 台の変圧器について全候補を計算する。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    df = clean(load_raw(data_dir / f"{name}.csv"))
    frame = build_all(df)
    alts = {k: build_all(df, plan) for k, plan in make_plans(df).items()}

    def tasks():
        for start in VAL_MONTHS.append(TEST_MONTHS):
            for window, days in WINDOWS.items():
                train, test = split_fold(frame, start, days)
                tests = {"base": test}
                if start in TEST_MONTHS:
                    tests |= {k: a.loc[test.index] for k, a in alts.items()}
                for kind in ("lgbm", "ridge"):
                    for use_plan in (True, False):
                        yield delayed(run_fold)(train, tests, kind, window, use_plan)

    parts = Parallel(n_jobs=n_workers, pre_dispatch=n_workers)(tasks())
    preds = pd.concat(parts).groupby(level=0).first()
    result = frame.loc[preds.index, KEEP].join(preds)
    result.to_parquet(out_dir / f"{name}_candidates.parquet", index=False)
    print(name, result.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.dataset:
        run(dataset, args.data_dir, args.out_dir, args.workers)
