"""負荷の効果を熱モデルで表すモデルの、精度と負荷応答を評価する。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from compare_features import BANDS, DEV_H, DEV_MONTHS, load_frames, pick_columns
from evaluate_candidates import REPORT_H, diff_table
from evaluate_weather import MONTHS, choose_kinds
from joblib import Parallel, delayed

from ett_forecast.data import LOADS, clean, load_external, load_raw
from ett_forecast.evaluate import TEST_MONTHS, rolling_margin, split_fold
from ett_forecast.extra import GROUPS
from ett_forecast.features import HORIZONS, PLAN_PREFIX
from ett_forecast.models import make_model
from ett_forecast.thermal import LOAD_TERMS, fit_effects, fit_table, load_effect

# 要件: 負荷応答も改善する
ESTIMATE_END = pd.Timestamp("2017-07-01")
LOAD_CUT = 0.8


def read_inputs(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """油温・負荷と気象を読む。

    要件:
        負荷応答も改善する
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    df = clean(load_raw(Path("data") / f"{name}.csv"))
    return df, load_external(name)


def run_month(
    frame: pd.DataFrame,
    month: pd.Timestamp,
    cols: list[str],
    kinds: dict,
    df: pd.DataFrame,
    table: pd.DataFrame,
) -> pd.DataFrame:
    """1 か月分を学習・予測する。計画負荷は熱モデルだけに渡す。

    要件:
        負荷応答も改善する
    """
    coef = fit_effects(table[table["target"] < month])
    effect = pd.concat(
        [load_effect(df, df, coef, h).rename(h) for h in frame["h"].astype(int).unique()], axis=1
    )
    long = effect.stack().rename("effect")
    keys = pd.MultiIndex.from_arrays([frame["origin"], frame["h"].astype(int)])
    effect = pd.Series(long.reindex(keys).to_numpy(), index=frame.index)

    train, test = split_fold(frame, month, None)
    p = pd.DataFrame(index=test.index)
    for k in ("ridge", "lgbm"):
        model = make_model(k).fit(train[cols], train["y"] - effect[train.index])
        p[k] = model.predict(test[cols])
    p["mean"] = p.mean(axis=1)
    rest = pd.concat([p.loc[test["h"].between(lo, hi), k] for (lo, hi), k in kinds.items()])
    out = pd.DataFrame({"rest": rest, "effect": effect[test.index]})
    out["pred_thermal"] = test["persistence"] + out["rest"] + out["effect"]
    return out


def predict(name: str, stage: str, workers: int) -> pd.DataFrame:
    """検証 (dev) またはテスト (test) の月について予測する。

    要件:
        負荷応答も改善する
    """
    horizons, months = (DEV_H, DEV_MONTHS) if stage == "dev" else (HORIZONS, MONTHS)
    frame = load_frames(name, horizons, [1.0])[1.0]
    df, weather = read_inputs(name)
    table = fit_table(df, weather)
    kinds = choose_kinds(name, "+all (noisy)", Path("outputs/results"))
    cols = [c for c in pick_columns(frame, GROUPS) if not c.startswith(PLAN_PREFIX)]
    parts = Parallel(n_jobs=workers, prefer="threads")(
        delayed(run_month)(frame, m, cols, kinds, df, table) for m in months
    )
    preds = pd.concat(parts)
    return frame.loc[preds.index, ["origin", "h", "target", "actual", "y"]].join(preds)


def estimate_ranges(name: str, n_boot: int = 300) -> pd.DataFrame:
    """負荷 20% 減の定常的な効果を、熱モデルの仮定を変えながら 95% 区間つきで推定する。

    区間は週単位のブートストラップ。2017-06 までのデータだけを使う。

    要件:
        負荷応答も改善する
    """
    df, weather = read_inputs(name)
    past = df[df.index < ESTIMATE_END]
    rows = []
    for power in (1, 2):
        s = pd.DataFrame({c: np.hypot(past[f"{c}UFL"], past[f"{c}ULL"]) for c in "HML"})
        mean_loss = (s**power).mean().to_numpy()
        for tau in (6.0, 9.0, 14.0):
            table = fit_table(past, weather, power, tau)
            groups = [g for _, g in table.groupby(table.index.to_period("W"))]
            rng = np.random.default_rng(0)

            def cut_effect(coef: pd.Series, loss=mean_loss, p=power) -> float:
                return -float(coef[LOAD_TERMS].to_numpy() @ loss) * (1 - LOAD_CUT**p)

            point = fit_effects(table)
            boot = [
                cut_effect(fit_effects(pd.concat([groups[i] for i in pick])))
                for pick in rng.integers(0, len(groups), (n_boot, len(groups)))
            ]
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append((power, tau, cut_effect(point), lo, hi, point["energized"]))
    return pd.DataFrame(rows, columns=["power", "tau", "cut20", "lo", "hi", "energized"])


def calibration(test: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """熱モデルの負荷効果が、テスト期間の油温の動きと合うかを傾きで確かめる（1 が理想）。

    負荷以外の予測を引いた残りを、予測した負荷効果に回帰する。区間は週ブートストラップ。

    要件:
        負荷応答も改善する
    """
    rows = []
    for h in REPORT_H:
        t = test[test["h"] == h]
        x, y = t["effect"], t["y"] - t["rest"]
        x, y = x - x.mean(), y - y.mean()
        week = t["origin"].dt.to_period("W")
        xy, xx = (x * y).groupby(week).sum().to_numpy(), (x * x).groupby(week).sum().to_numpy()
        pick = np.random.default_rng(0).integers(0, len(xx), (n_boot, len(xx)))
        boot = xy[pick].sum(axis=1) / xx[pick].sum(axis=1)
        rows.append((h, t["effect"].std(), xy.sum() / xx.sum(), *np.quantile(boot, [0.025, 0.975])))
    return pd.DataFrame(rows, columns=["h", "effect_sd", "slope", "lo", "hi"])


def evaluate(name: str, pred_dir: Path, out_dir: Path) -> None:
    """テスト期間の精度・余裕・負荷応答を前回のモデルと比べる。

    要件:
        負荷応答も改善する
    """
    new = pd.read_parquet(pred_dir / f"{name}_thermal.parquet")
    old = pd.read_parquet(pred_dir / f"{name}_weather.parquet")
    old = old[["origin", "h", "pred_weather", "weather_load0.8"]]
    frame = new.merge(old, on=["origin", "h"], validate="1:1")
    models = ["pred_weather", "pred_thermal"]
    for c in models:
        frame[f"margin_{c}"] = rolling_margin(frame, c, TEST_MONTHS)
    test = frame[frame["origin"] >= TEST_MONTHS[0]].copy()
    err = test[models].rsub(test["actual"], axis=0).abs()

    df, weather = read_inputs(name)
    table = fit_table(df, weather)
    cut = pd.Series(np.nan, index=test.index)
    for m in TEST_MONTHS:
        coef = fit_effects(table[table["target"] < m])
        month = (test["origin"] >= m) & (test["origin"] < m + pd.offsets.MonthBegin(1))
        for h in HORIZONS:
            # 起点 t より後だけ負荷を 0.8 倍にしたときの、油温の変化（熱モデルなので厳密に計算できる）
            full = load_effect(df, df, coef, h)
            less = _cut_after_origin(df, coef, h)
            rows = month & (test["h"] == h)
            cut[rows] = (less - full).reindex(test.loc[rows, "origin"]).to_numpy()
    test["cut_thermal"] = cut
    test["cut_weather"] = test["weather_load0.8"] - test["pred_weather"]

    tables = {
        "thermal_diff": diff_table(err, test, [("pred_thermal", "pred_weather")]),
        "thermal_margin": test.groupby("h")[[f"margin_{c}" for c in models]].mean().loc[REPORT_H],
        "thermal_load_response": test.groupby("h")[["cut_weather", "cut_thermal"]]
        .mean()
        .loc[REPORT_H],
        "thermal_calibration": calibration(test),
        "thermal_effect_ranges": estimate_ranges(name),
    }
    for key, t in tables.items():
        t.to_csv(out_dir / f"{name}_{key}.csv", index=t.index.name == "h")
        print(f"\n== {name} {key}\n{t.round(3).to_string()}")


def _cut_after_origin(df: pd.DataFrame, coef: pd.Series, h: int) -> pd.Series:
    """起点の状態は実績のまま、起点より後の負荷だけを LOAD_CUT 倍にした負荷効果。

    要件:
        負荷応答も改善する
    """
    return load_effect(df, df[LOADS] * LOAD_CUT, coef, h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["dev", "predict", "evaluate"], required=True)
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    results, predictions = Path("outputs/results"), Path("outputs/predictions")
    for dataset in args.dataset:
        if args.stage == "evaluate":
            evaluate(dataset, predictions, results)
            continue
        out = predict(dataset, args.stage, args.workers)
        if args.stage == "predict":
            out.to_parquet(predictions / f"{dataset}_thermal.parquet")
            continue
        err = (out["actual"] - out["pred_thermal"]).abs()
        ref = pd.read_csv(results / f"{dataset}_feature_comparison.csv", index_col=0)
        chosen = choose_kinds(dataset, "+all (noisy)", results)
        rows = []
        for lo, hi in BANDS:
            band = f"{lo}-{hi}h"
            before = ref.loc[f"+all (noisy)|{chosen[lo, hi]}", band]
            rows.append((band, before, err[out["h"].between(lo, hi)].mean()))
        dev = pd.DataFrame(rows, columns=["band", "weather", "thermal"])
        dev.to_csv(results / f"{dataset}_thermal_validation.csv", index=False)
        print(f"\n== {dataset} 検証 MAE\n{dev.round(3).to_string(index=False)}")
