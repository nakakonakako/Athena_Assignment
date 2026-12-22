"""追加データを使うモデルを、テスト期間で前回のモデル・単純予測と比べる。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from compare_features import BANDS, SETS, load_frames, pick_columns
from evaluate_candidates import BASELINES, REPORT_H, add_blends, compose, diff_table, select
from joblib import Parallel, delayed

from ett_forecast.data import LOADS, clean, load_raw
from ett_forecast.evaluate import TEST_MONTHS, rolling_margin, split_fold
from ett_forecast.features import HORIZONS, build_all
from ett_forecast.models import make_model

# 要件: モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
# 余裕の計算に直近 60 日の誤差が要るので、テストの 2 か月前から予測する
MONTHS = pd.date_range("2017-09-01", TEST_MONTHS[-1], freq="MS")
# 名前: (特徴量の組, 学習時の予報誤差の倍率, 検証結果の行名)
VARIANTS = {
    "internal": ("+other+m15", 0.0, "+other+m15"),
    "weather": ("+all", 1.0, "+all (noisy)"),
    "weather_perfect": ("+all", 0.0, "+all"),
}


def choose_kinds(name: str, row: str, out_dir: Path) -> dict[tuple[int, int], str]:
    """予測先の区間ごとに、検証期間の誤差が最小の手法を選ぶ。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    score = pd.read_csv(out_dir / f"{name}_feature_comparison.csv", index_col=0)
    rows = score.loc[[f"{row}|{k}" for k in ("ridge", "lgbm", "mean")]]
    return {(lo, hi): rows[f"{lo}-{hi}h"].idxmin().split("|")[1] for lo, hi in BANDS}


def run_month(
    train: pd.DataFrame, tests: dict[str, pd.DataFrame], cols: list[str], kinds: dict
) -> pd.DataFrame:
    """1 か月分を学習し、区間ごとに選んだ手法で予測する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    fitted = {k: make_model(k).fit(train[cols], train["y"]) for k in ("ridge", "lgbm")}
    out = {}
    for label, test in tests.items():
        p = pd.DataFrame({k: m.predict(test[cols]) for k, m in fitted.items()}, index=test.index)
        p["mean"] = p.mean(axis=1)
        parts = [p.loc[test["h"].between(lo, hi), k] for (lo, hi), k in kinds.items()]
        out[label] = pd.concat(parts) + test["persistence"]
    return pd.DataFrame(out).astype("float32")


def predict(name: str, out_dir: Path, pred_dir: Path, workers: int) -> None:
    """全構成の予測を計算して保存する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    frames = load_frames(name, HORIZONS, [0.0, 1.0, 2.0])
    df = clean(load_raw(Path("data") / f"{name}.csv"))
    scaled = build_all(df, df[LOADS] * 0.8)
    plan_cols = [c for c in scaled if c.startswith("plan_")]
    less_load = frames[1.0].copy()
    less_load[plan_cols] = scaled[plan_cols]

    jobs = []
    for label, (groups, scale, row) in VARIANTS.items():
        frame = frames[scale]
        cols, kinds = pick_columns(frame, SETS[groups]), choose_kinds(name, row, out_dir)
        print(name, label, kinds)
        for m in MONTHS:
            train, test = split_fold(frame, m, None)
            tests = {f"pred_{label}": test}
            if label == "weather":
                tests["weather_noise2"] = frames[2.0].loc[test.index]
                tests["weather_load0.8"] = less_load.loc[test.index]
            jobs.append(delayed(run_month)(train, tests, cols, kinds))
    parts = Parallel(n_jobs=workers, prefer="threads")(jobs)
    preds = pd.concat(parts).groupby(level=0).first()
    keep = ["origin", "h", "target", "actual", *BASELINES]
    frames[0.0].loc[preds.index, keep].join(preds).to_parquet(pred_dir / f"{name}_weather.parquet")


def evaluate(name: str, out_dir: Path, pred_dir: Path) -> dict[str, pd.DataFrame]:
    """集計表を作り、CSV に保存する。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    old = add_blends(pd.read_parquet(pred_dir / f"{name}_candidates.parquet"))
    old["pred_previous"] = compose(old, select(old, "plan")[1])
    new = pd.read_parquet(pred_dir / f"{name}_weather.parquet")
    frame = new.merge(old[["origin", "h", "pred_previous"]], on=["origin", "h"], validate="1:1")
    models = [*BASELINES, "pred_previous", *(f"pred_{v}" for v in VARIANTS), "weather_noise2"]
    for c in models:
        frame[f"margin_{c}"] = rolling_margin(frame, c, TEST_MONTHS)
    test = frame[frame["origin"] >= TEST_MONTHS[0]]
    assert len(test) == (old["origin"] >= TEST_MONTHS[0]).sum()
    err = test[models].rsub(test["actual"], axis=0).abs()
    mae = err.groupby(test["h"]).mean()
    mae.loc["all"] = err.mean()
    margin = test[[f"margin_{c}" for c in models]].groupby(test["h"]).mean().loc[REPORT_H]
    covered = pd.DataFrame({c: test["actual"] <= test[c] + test[f"margin_{c}"] for c in models})
    tables = {
        "weather_mae": mae,
        "weather_mae_monthly": err.groupby(test["origin"].dt.to_period("M")).mean(),
        "weather_margin": margin,
        "weather_coverage": covered.groupby(test["h"]).mean().loc[REPORT_H],
        "weather_diff": diff_table(
            err,
            test,
            [
                ("pred_weather", "pred_previous"),
                ("pred_internal", "pred_previous"),
                ("weather_noise2", "pred_previous"),
            ],
        ),
        "weather_load_response": (test["weather_load0.8"] - test["pred_weather"])
        .groupby(test["h"])
        .mean()
        .loc[REPORT_H]
        .to_frame("load_x0.8"),
    }
    for key, t in tables.items():
        t.to_csv(out_dir / f"{name}_{key}.csv", index=key != "weather_diff")
    return tables


def plot(results: dict[str, dict[str, pd.DataFrame]], fig_dir: Path) -> None:
    """単純予測・前回・気象ありの MAE を予測先ごとに描く。

    要件:
        モデルの改善をしてみてほしいかな。データの追加や拡張に関しての検討はできそうなの？
    """
    style = {
        "best_naive": ("#f47230", "Best naive"),
        "pred_previous": ("#00b894", "Previous model"),
        "pred_weather": ("#257de0", "With weather forecast (simulated error)"),
    }
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8))
    for ax, (name, t) in zip(axes, results.items(), strict=True):
        mae = t["weather_mae"].drop("all")
        mae["best_naive"] = mae[BASELINES].min(axis=1)
        for col, (color, label) in style.items():
            ax.plot(mae.index.astype(int), mae[col], color=color, lw=2, marker="o", label=label)
        ax.set_title(f"{name}: Test MAE", loc="left")
        ax.set_xlabel("Forecast horizon [h]")
        ax.set_ylabel("degC")
        ax.set_xticks(REPORT_H)
        ax.set_ylim(0)
        ax.grid(axis="y", color="#e7e7e7")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(fig_dir / "test_mae_weather.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["predict", "evaluate"], required=True)
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out_dir, pred_dir = Path("outputs/results"), Path("outputs/predictions")
    if args.stage == "predict":
        for dataset in args.dataset:
            predict(dataset, out_dir, pred_dir, args.workers)
    else:
        results = {n: evaluate(n, out_dir, pred_dir) for n in ("ETTh1", "ETTh2")}
        plot(results, Path("outputs/figures/modeling"))
        pd.set_option("display.width", 220, "display.max_columns", 30)
        for name, tables in results.items():
            for key, t in tables.items():
                shown = t.loc[[*REPORT_H, "all"]] if key == "weather_mae" else t
                print(f"\n== {name} {key}\n{shown.round(3).to_string()}")
