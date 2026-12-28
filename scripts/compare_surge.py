"""急変が起きそうなときだけモデルを切り替える方法を、普段のモデルと比べる。

方法は検証期間（2017-03〜10）で決め、テスト期間で効果を確かめる。
熱モデルを組み合わせる前の構成で比べる。
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from compare_features import DEV_MONTHS, load_frames, pick_columns
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge

from ett_forecast.evaluate import TEST_MONTHS, block_bootstrap_diff, split_fold
from ett_forecast.extra import GROUPS
from ett_forecast.models import make_lgbm, make_model

# 要件: うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
HORIZONS = (1, 3, 6, 12, 24)
SURGE_SD = 1.3  # 前日同時刻からの変化が、標準偏差のこの倍数を超えたら急変とみなす
SWITCH_AT = 0.4  # 急変の確率がこの値以上なら、急変向けのモデルを使う
META = ["origin", "target", "h", "y", "actual", "persistence", "seasonal_naive"]


def surge_classifier() -> lgb.LGBMClassifier:
    """急変が起きる確率を出すモデル。

    要件:
        うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
    """
    return lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=100,
        colsample_bytree=0.5,
        subsample=0.7,
        subsample_freq=1,
        random_state=0,
        n_jobs=4,
        verbose=-1,
    )


def run_month(frame: pd.DataFrame, month: pd.Timestamp, cols: list[str]) -> pd.DataFrame:
    """1 か月分について、普段のモデル、急変向けのモデル、急変の確率を予測する。

    要件:
        うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
    """
    train, test = split_fold(frame, month, None)
    x, y, x_test = train[cols], train["y"], test[cols]
    change = train["actual"] - train["seasonal_naive"]
    sd = change.groupby(train["h"]).transform("std")
    weight = 1 + 2 * (change.abs() / change.std()).clip(upper=3)
    out = pd.DataFrame(index=test.index)
    out["ridge"] = make_model("ridge").fit(x, y).predict(x_test)
    out["lgbm"] = make_lgbm().fit(x, y).predict(x_test)
    out["surge"] = make_lgbm().fit(x, y, sample_weight=weight).predict(x_test)
    up = surge_classifier().fit(x, change > SURGE_SD * sd).predict_proba(x_test)[:, 1]
    down = surge_classifier().fit(x, change < -SURGE_SD * sd).predict_proba(x_test)[:, 1]
    out["risk"] = np.maximum(up, down)
    return out


def recent_misses(p: pd.DataFrame, col: str) -> pd.DataFrame:
    """起点の時点でわかっている、それまでの予測の外れ。

    要件:
        うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
    """
    e = p.assign(error=p["actual"] - p[col]).pivot(index="target", columns="h", values="error")
    smooth = e.rolling(3, min_periods=1).mean()
    x = pd.concat([e.add_prefix("last_"), smooth.add_prefix("mean3_")], axis=1)
    return x.reindex(p["origin"]).set_index(p.index)


def correct_by_recent(p: pd.DataFrame, col: str, months: pd.DatetimeIndex) -> pd.Series:
    """直前の外れから、次の予測のずれを推定して足す。過去の月の予測だけで学習する。

    要件:
        うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
    """
    x = recent_misses(p, col)
    ready = x.notna().all(axis=1)
    error = (p["actual"] - p[col]).clip(-8, 8)
    out = p[col].copy()
    for m in months:
        in_month = p["origin"].dt.to_period("M") == m.to_period("M")
        for h in HORIZONS:
            past = ready & (p["h"] == h) & (p["target"] < m)
            now = ready & (p["h"] == h) & in_month
            sd = x[past].std().replace(0, 1)
            model = Ridge(30.0, fit_intercept=False).fit(x[past] / sd, error[past])
            out[now] += model.predict(x[now] / sd)
    return out


def combine(p: pd.DataFrame, name: str) -> pd.DataFrame:
    """普段の予測、急変を重視した予測、切り替えと直前の外れによる補正を作る。

    普段の予測の手法は、検証期間で何時間先かごとに選んだものに合わせる。

    要件:
        うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
    """
    out = p.copy()
    mean = (p["ridge"] + p["lgbm"]) / 2
    if name == "ETTh1":
        usual = mean.where(p["h"] > 3, p["ridge"])
        surge = (p["ridge"] + p["surge"]) / 2
    else:
        usual = p["lgbm"].where(p["h"] > 3, mean).where(p["h"] > 1, p["ridge"])
        surge = p["surge"]
    out["usual"] = p["persistence"] + usual
    out["surge_weighted"] = p["persistence"] + surge
    out["switched"] = out["usual"].where(p["risk"] < SWITCH_AT, out["surge_weighted"])
    out["switched_corrected"] = correct_by_recent(out, "switched", [*DEV_MONTHS[2:], *TEST_MONTHS])
    return out


def summarize(p: pd.DataFrame) -> pd.DataFrame:
    """全体、急上昇、急下降の誤差を、普段の予測と比べる。

    急上昇・急下降は、前日同時刻からの変化が上位・下位 5% の時刻。

    要件:
        うーん、なんかうまいこと副作用を出さずに予測する方法ないかなぁ。そこだけ重点的に学習する以外のアプローチがいるってことよね？ちょっと検討してみて
    """
    change = p["actual"] - p["seasonal_naive"]
    rank = change.groupby(p["h"]).rank(pct=True)
    groups = {"all": rank > 0, "rise": rank >= 0.95, "fall": rank <= 0.05}
    rows = []
    for method in ("surge_weighted", "switched", "switched_corrected"):
        for label, g in groups.items():
            new = (p["actual"] - p[method])[g].abs()
            old = (p["actual"] - p["usual"])[g].abs()
            diff = np.array(block_bootstrap_diff(new, old, p["origin"][g])) / old.mean()
            rows.append((method, label, old.mean(), new.mean(), *diff))
    cols = ["method", "group", "mae_usual", "mae_new", "diff_ratio", "lo", "hi"]
    return pd.DataFrame(rows, columns=cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["ETTh1", "ETTh2"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for name in args.dataset:
        frame = load_frames(name, HORIZONS, [1.0])[1.0]
        cols = pick_columns(frame, GROUPS)
        parts = Parallel(n_jobs=args.workers, prefer="threads")(
            delayed(run_month)(frame, m, cols) for m in [*DEV_MONTHS, *TEST_MONTHS]
        )
        preds = pd.concat(parts)
        preds = combine(frame.loc[preds.index, META].join(preds), name)
        # 要件: もう少し原因を詳しく探ってみてほしい。今のモデルでその部分を対処できる方法があるか調査して
        preds.to_parquet(Path("outputs/predictions") / f"{name}_surge.parquet")
        periods = {
            "validation": preds["origin"].between(DEV_MONTHS[2], TEST_MONTHS[0], inclusive="left"),
            "test": preds["origin"] >= TEST_MONTHS[0],
        }
        table = pd.concat([summarize(preds[k]).assign(period=v) for v, k in periods.items()])
        table.to_csv(Path("outputs/results") / f"{name}_surge.csv", index=False)
        print(f"\n== {name}\n{table.round(3).to_string()}")
