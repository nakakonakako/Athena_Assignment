"""候補の予測からモデルを選び、精度・計画負荷の効果・運用上の余裕を集計する。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ett_forecast.evaluate import TEST_MONTHS, block_bootstrap_diff, rolling_margin

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
BASELINES = ["persistence", "seasonal_naive", "daily_shape"]
REPORT_H = [1, 3, 6, 12, 24]
# 予測先ごとに選ぶと検証期間のノイズを拾うため、区間でまとめて選ぶ
BANDS = [(1, 1), (2, 3), (4, 6), (7, 12), (13, 24)]
SCALES = ["scale_0.8", "scale_0.9", "scale_1.1", "scale_1.2"]
STYLE = {
    "persistence": ("#f47230", "Persistence"),
    "seasonal_naive": ("#00b894", "Same hour yesterday"),
    "pred_plan": ("#257de0", "Model (planned load)"),
}


def add_blends(frame: pd.DataFrame) -> pd.DataFrame:
    """Ridge と LightGBM の平均を候補に加える。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    for c in [c for c in frame.columns if "|ridge" in c]:
        frame[c.replace("|ridge", "|mean")] = (frame[c] + frame[c.replace("|ridge", "|lgbm")]) / 2
    return frame


def select(frame: pd.DataFrame, loads: str) -> tuple[pd.DataFrame, dict]:
    """検証期間の MAE が最小の候補を、予測先の区間ごとに選ぶ。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    cands = [c for c in frame if c.startswith(f"{loads}|") and c.count("|") == 2] + BASELINES
    val = frame[frame["origin"] < TEST_MONTHS[0]]
    rows, chosen = [], {}
    for lo, hi in BANDS:
        v = val[val["h"].between(lo, hi)]
        scores = v[cands].rsub(v["actual"], axis=0).abs().mean()
        chosen[lo, hi] = scores.idxmin()
        rows.append(scores.rename(f"{lo}-{hi}h"))
    return pd.DataFrame(rows), chosen


def compose(frame: pd.DataFrame, chosen: dict, alt: str = "") -> pd.Series:
    """区間ごとに選んだ候補をつないで 1 本の予測にする。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    out = pd.Series(np.nan, index=frame.index)
    for (lo, hi), c in chosen.items():
        m = frame["h"].between(lo, hi)
        out[m] = frame.loc[m, c if c in BASELINES else c + alt]
    return out


def horizon_table(err: pd.DataFrame, h: pd.Series) -> pd.DataFrame:
    """予測先別と全体の平均を並べる。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    table = err.groupby(h).mean()
    table.loc["all"] = err.mean()
    return table


def diff_table(err: pd.DataFrame, test: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """MAE の差と、週単位ブートストラップの 95% 区間を並べる。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    rows = []
    for a, b in pairs:
        for h in [*REPORT_H, "all"]:
            m = test["h"].notna() if h == "all" else test["h"] == h
            d = block_bootstrap_diff(err.loc[m, a], err.loc[m, b], test.loc[m, "origin"])
            rows.append((a, b, h, err.loc[m, a].mean(), err.loc[m, b].mean(), *d))
    return pd.DataFrame(rows, columns=["a", "b", "h", "mae_a", "mae_b", "diff", "lo", "hi"])


def evaluate(name: str, pred_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """1 台の変圧器の集計表を作り、CSV に保存する。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    frame = add_blends(pd.read_parquet(pred_dir / f"{name}_candidates.parquet"))
    tables = {}
    for loads in ("plan", "hist"):
        tables[f"validation_{loads}"], chosen = select(frame, loads)
        frame[f"pred_{loads}"] = compose(frame, chosen)
        print(name, loads, chosen)
        if loads == "plan":
            for alt in [*SCALES, "noise1pct"]:
                frame[alt] = compose(frame, chosen, f"|{alt}")

    models = [*BASELINES, "pred_hist", "pred_plan"]
    for c in models:
        frame[f"margin_{c}"] = rolling_margin(frame, c, TEST_MONTHS)
    test = frame[frame["origin"] >= TEST_MONTHS[0]]
    cands = [c for c in frame if c.count("|") == 2]
    err = test[[*models, "noise1pct", *cands]].rsub(test["actual"], axis=0).abs()

    tables["test_mae"] = horizon_table(err[[*models, "noise1pct"]], test["h"])
    tables["test_mae_monthly"] = err[models].groupby(test["origin"].dt.to_period("M")).mean()
    tables["test_diff"] = diff_table(err, test, [("pred_plan", b) for b in BASELINES])
    # 学習期間とモデルをそろえ、計画負荷の有無だけを変えた比較
    pairs = [(c, c.replace("plan|", "hist|")) for c in cands if c.startswith("plan|")]
    tables["plan_ablation"] = diff_table(err, test, pairs)

    rows = []
    for c in models:
        over = test["actual"] - test[c] - test[f"margin_{c}"]
        for h in REPORT_H:
            m = test["h"] == h
            rows.append((c, h, test.loc[m, f"margin_{c}"].mean(), (over[m] <= 0).mean()))
    tables["test_margin"] = pd.DataFrame(rows, columns=["model", "h", "margin", "coverage"])
    tables["load_response"] = (
        test[SCALES].sub(test["pred_plan"], axis=0).groupby(test["h"]).mean().loc[REPORT_H]
    )
    for key, t in tables.items():
        t.to_csv(
            out_dir / f"{name}_{key}.csv",
            index=isinstance(t.index[0], (str, pd.Period)) or t.index.name == "h",
        )
    return tables


def plot(all_tables: dict[str, dict[str, pd.DataFrame]], fig_dir: Path) -> None:
    """予測先別の MAE と、95% をカバーするのに必要な余裕を描く。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    n = len(all_tables)
    for key in ("mae", "margin"):
        fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 3.8), squeeze=False)
        for ax, (name, t) in zip(axes[0], all_tables.items(), strict=True):
            for col, (color, label) in STYLE.items():
                if key == "mae":
                    s = t["test_mae"][col].drop("all")
                else:
                    m = t["test_margin"]
                    s = m[m["model"] == col].set_index("h")["margin"]
                ax.plot(s.index.astype(int), s.values, color=color, lw=2, marker="o", label=label)
            title = "Test MAE" if key == "mae" else "Safety margin for 95% coverage"
            ax.set_title(f"{name}: {title}", loc="left")
            ax.set_xlabel("Forecast horizon [h]")
            ax.set_ylabel("degC")
            ax.set_xticks(REPORT_H)
            ax.set_ylim(0)
            ax.grid(axis="y", color="#e7e7e7")
            ax.set_axisbelow(True)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(fig_dir / f"test_{key}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/figures/modeling"))
    args = parser.parse_args()
    for d in (args.out_dir, args.fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    results = {n: evaluate(n, args.pred_dir, args.out_dir) for n in ("ETTh1", "ETTh2")}
    plot(results, args.fig_dir)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    for name, tables in results.items():
        for key, t in tables.items():
            shown = t.loc[[*REPORT_H, "all"]] if key == "test_mae" else t
            if key == "plan_ablation":
                shown = t[t["h"].isin([1, 6, 24, "all"])]
            print(f"\n== {name} {key}\n{shown.round(3).to_string()}")
