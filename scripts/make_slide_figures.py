"""報告スライド用の図（SVG）と、最終モデルの数値一覧を作る。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evaluate_candidates import BASELINES, REPORT_H
from matplotlib import font_manager

from ett_forecast.data import clean, load_external, load_raw
from ett_forecast.evaluate import TEST_MONTHS, rolling_margin

# 要件: スライドを作る
INK, SUB, GRID = "#191919", "#666666", "#e7e7e7"
MAIN, LIGHT, ACCENT, BASE = "#257de0", "#84b9f3", "#f47230", "#8a8a8a"
NAMES = {"ETTh1": "変圧器1", "ETTh2": "変圧器2"}
RESULTS, PREDS = Path("outputs/results"), Path("outputs/predictions")


def setup(font_dir: Path | None) -> None:
    """日本語フォントと図の見た目を設定する。

    要件:
        スライドを作る
    """
    if font_dir is not None:
        for f in font_dir.glob("*.ttf"):
            font_manager.fontManager.addfont(f)
    plt.rcParams.update(
        {
            "font.family": ["Slide Sans JP" if font_dir else "Noto Sans CJK JP", "IPAGothic"],
            "font.size": 14,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c2c2c2",
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "text.color": INK,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "lines.linewidth": 2.2,
        }
    )


def save(fig: plt.Figure, name: str, out: Path) -> None:
    """文字をアウトライン化した SVG で保存する。

    要件:
        スライドを作る
    """
    fig.savefig(out / f"{name}.svg", transparent=True)
    plt.close(fig)


def read_test(name: str) -> pd.DataFrame:
    """最終モデルと単純予測の、テスト期間の予測と余裕を読む。

    要件:
        スライドを作る
    """
    final = pd.read_parquet(PREDS / f"{name}_thermal.parquet")
    naive = pd.read_parquet(PREDS / f"{name}_weather.parquet")[["origin", "h", *BASELINES]]
    frame = final.merge(naive, on=["origin", "h"], validate="1:1")
    for c in [*BASELINES, "pred_thermal"]:
        frame[f"margin_{c}"] = rolling_margin(frame, c, TEST_MONTHS)
    return frame[frame["origin"] >= TEST_MONTHS[0]]


def summarize(tests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """予測先ごとに、単純予測の最良値と最終モデルを比べる。

    要件:
        スライドを作る
    """
    rows = []
    for name, t in tests.items():
        for h, q in t.groupby("h"):
            mae = {c: (q["actual"] - q[c]).abs().mean() for c in [*BASELINES, "pred_thermal"]}
            covered = q["actual"] <= q["pred_thermal"] + q["margin_pred_thermal"]
            rows.append(
                {
                    "data": name,
                    "h": int(h),
                    "naive_mae": min(mae[c] for c in BASELINES),
                    "model_mae": mae["pred_thermal"],
                    "naive_margin": min(q[f"margin_{c}"].mean() for c in BASELINES),
                    "model_margin": q["margin_pred_thermal"].mean(),
                    "coverage": covered.mean(),
                }
            )
    return pd.DataFrame(rows)


def fig_profile(out: Path) -> None:
    """油温・外気温・負荷の時刻別の平均。

    要件:
        スライドを作る
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 5.2), sharex=True)
    for j, (name, label) in enumerate(NAMES.items()):
        df = clean(load_raw(f"data/{name}.csv")).loc[:"2017-06-30"]
        w = load_external(name)
        series = [
            ("油温 [℃]", df["OT"], MAIN),
            ("外気温 [℃]", w["temp"].reindex(df.index), ACCENT),
            ("負荷 HUFL", df["HUFL"], BASE),
        ]
        for i, (title, s, color) in enumerate(series):
            ax, prof = axes[i, j], s.groupby(s.index.hour).mean()
            ax.plot(prof, color=color)
            ax.plot(prof.idxmax(), prof.max(), "o", color=color, ms=8)
            ax.annotate(
                f"{prof.idxmax()}時",
                (prof.idxmax(), prof.max()),
                xytext=(9, -4),
                textcoords="offset points",
                fontweight="bold",
            )
            ax.set_title(f"{label}：{title}", fontsize=13)
            ax.margins(y=0.2)
            ax.set_xticks([0, 6, 12, 18, 23])
    for ax in axes[-1]:
        ax.set_xlabel("時刻")
    fig.tight_layout()
    save(fig, "profile", out)


def fig_restart(out: Path) -> None:
    """停止と復電の前後の負荷・油温・外気温。

    要件:
        スライドを作る
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    df = load_raw("data/ETTh1.csv").loc["2016-12-04 12:00":"2016-12-08 12:00"]
    w = load_external("ETTh1")
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.2), sharex=True)
    series = [
        ("負荷（高圧側の皮相負荷）", np.hypot(df["HUFL"], df["HULL"]), BASE),
        ("油温 [℃]", df["OT"], MAIN),
        ("外気温 [℃]", w["temp"].reindex(df.index), ACCENT),
    ]
    for ax, (title, s, color) in zip(axes, series, strict=True):
        ax.axvspan(
            pd.Timestamp("2016-12-05 09:00"), pd.Timestamp("2016-12-07 18:00"), color="#eeeeee"
        )
        ax.plot(s, color=color)
        ax.set_title(title, fontsize=13)
    axes[0].text(pd.Timestamp("2016-12-06 13:00"), 9, "停止中", ha="center", color=SUB)
    t0, t1 = pd.Timestamp("2016-12-07 19:00"), pd.Timestamp("2016-12-08 03:00")
    axes[1].plot([t0, t1], df["OT"][[t0, t1]], "o", color=MAIN, ms=8)
    axes[1].annotate(
        f"{df['OT'][t0]:.1f}",
        (t0, df["OT"][t0]),
        xytext=(8, -12),
        textcoords="offset points",
        fontweight="bold",
    )
    axes[1].annotate(
        f"{df['OT'][t1]:.1f}",
        (t1, df["OT"][t1]),
        xytext=(-14, 9),
        textcoords="offset points",
        fontweight="bold",
    )
    days = pd.date_range("2016-12-05", "2016-12-08")
    axes[-1].set_xticks(days, [f"{d.month}/{d.day}" for d in days])
    fig.tight_layout()
    save(fig, "restart", out)


def fig_mae(summary: pd.DataFrame, out: Path) -> None:
    """予測先ごとの誤差。

    要件:
        スライドを作る
        ちょっと「読み取れること」とか「そう考える理由」とか文体が柔らかすぎ。直してほしい
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))
    for ax, (name, label) in zip(axes, NAMES.items(), strict=True):
        s = summary[summary["data"] == name].set_index("h")
        ax.plot(s["naive_mae"], color=BASE)
        ax.plot(s["model_mae"], color=MAIN)
        ax.text(24.4, s["naive_mae"][24], "単純予測", color=SUB, va="center")
        ax.text(24.4, s["model_mae"][24], "モデル", fontweight="bold", va="center")
        for h in (6, 12, 24):
            ax.plot([h, h], s.loc[h, ["model_mae", "naive_mae"]], color=ACCENT, lw=1.4, ls=":")
            mid = s.loc[h, ["model_mae", "naive_mae"]].mean()
            cut = 1 - s["model_mae"][h] / s["naive_mae"][h]
            ax.text(
                h + 0.3 if h == 6 else h - 0.3,
                mid + (0.06 * s["naive_mae"].max() if (name, h) == ("ETTh1", 6) else 0),
                f"−{cut:.0%}",
                ha="left" if h == 6 else "right",
                va="center",
                fontweight="bold",
            )
        ax.set_title(f"{label}：平均絶対誤差 (MAE) [℃]")
        ax.set_xlabel("予測先 [時間]")
        ax.set_xticks([1, 3, 6, 12, 18, 24])
        ax.set_xlim(0.5, 30)
        ax.set_ylim(0)
    fig.tight_layout()
    save(fig, "mae", out)


def fig_sources(summary: pd.DataFrame, out: Path) -> None:
    """使うデータを増やしたときの、全予測先の平均誤差。

    要件:
        スライドを作る
    """
    rows = {
        "単純予測": None,
        "油温・計画負荷": "pred_previous",
        "＋15分データ・隣の変圧器": "pred_internal",
        "＋気象（予報に誤差あり）": "pred_weather",
        "＋気象（予報が完全）": "pred_weather_perfect",
    }
    colors = [BASE, LIGHT, LIGHT, MAIN, "#cce3fd"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.7), sharey=True)
    for ax, (name, label) in zip(axes, NAMES.items(), strict=True):
        mae = pd.read_csv(RESULTS / f"{name}_weather_mae.csv", index_col=0).loc["all"]
        naive = summary.loc[summary["data"] == name, "naive_mae"].mean()
        values = [naive if c is None else mae[c] for c in rows.values()]
        ax.barh(list(rows), values, color=colors, height=0.62)
        for i, v in enumerate(values):
            ax.text(v, i, f" {v:.2f}", va="center", fontweight="bold")
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_xlim(0, max(values) * 1.15)
        ax.set_title(f"{label}：1〜24時間先の平均 MAE [℃]")
        print(name, dict(zip(rows, np.round(values, 3), strict=True)))
    axes[0].invert_yaxis()  # 縦軸は共有なので 1 回だけ反転する
    fig.tight_layout()
    save(fig, "sources", out)


def fig_margin(summary: pd.DataFrame, out: Path) -> None:
    """95% を収めるのに必要な余裕。

    要件:
        スライドを作る
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharey=True)
    for ax, (name, label) in zip(axes, NAMES.items(), strict=True):
        s = summary[summary["data"] == name].set_index("h").loc[[6, 24]]
        x = np.arange(2)
        for dx, col, color in [(-0.2, "naive_margin", BASE), (0.2, "model_margin", MAIN)]:
            bars = ax.bar(x + dx, s[col], 0.37, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontweight="bold")
        ax.set_xticks(x, ["6時間先", "24時間先"])
        ax.set_title(f"{label}：余裕 [℃]", pad=22)
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BASE, MAIN)]
    fig.legend(handles, ["単純予測", "モデル"], ncol=2, loc="lower center")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "margin", out)


def fig_coverage(tests: dict[str, pd.DataFrame], out: Path) -> None:
    """24 時間先で、実際の油温が余裕に収まった割合の月別推移。

    要件:
        スライドを作る
        ちょっと「読み取れること」とか「そう考える理由」とか文体が柔らかすぎ。直してほしい
    """
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot([-0.3, 7.15], [95, 95], color=ACCENT, lw=1.6, ls="--")
    ax.text(7.25, 95, "目標 95%", va="center")
    table = {}
    for (name, label), color in zip(NAMES.items(), (MAIN, BASE), strict=True):
        q = tests[name].query("h == 24")
        ok = q["actual"] <= q["pred_thermal"] + q["margin_pred_thermal"]
        s = ok.groupby(q["origin"].dt.to_period("M")).mean() * 100
        ax.plot(range(len(s)), s, "o-", color=color, ms=7, label=label)
        right = name == "ETTh2"  # 2 台の最低が同じ月に重なるので、片方は右に書く
        ax.annotate(
            f"{s.min():.0f}%",
            (int(s.argmin()), s.min()),
            xytext=(26, -4) if right else (0, -19),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
        table[name] = s
    ax.set_xticks(range(8), [f"{p.month}月" for p in s.index])
    ax.set_xlim(-0.3, 9.3)
    ax.set_ylim(80, 101)
    ax.set_title("余裕に収まった割合 [%]（24時間先、月別）")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "coverage", out)
    pd.DataFrame(table).round(2).to_csv(RESULTS / "final_coverage_monthly_24h.csv")


def fig_response(out: Path) -> None:
    """計画負荷を 20% 減らしたときの油温の変化。

    要件:
        スライドを作る
    """
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for y, (name, label) in enumerate(NAMES.items()):
        r = pd.read_csv(RESULTS / f"{name}_thermal_load_response.csv", index_col=0)
        rng = pd.read_csv(RESULTS / f"{name}_thermal_effect_ranges.csv")
        lo, hi, p = rng["lo"].min(), rng["hi"].max(), r.loc[24, "cut_thermal"]
        ax.plot([lo, hi], [y, y], color=LIGHT, lw=12, solid_capstyle="butt")
        ax.plot(p, y, "o", color=MAIN, ms=13)
        ax.text(p, y - 0.24, f"{p:.1f}℃".replace("-", "−"), ha="center", fontweight="bold")
        print(name, "負荷 20% 減", round(p, 2), "幅", round(lo, 2), round(hi, 2), label)
    ax.axvline(0, color="#c2c2c2")
    ax.set_yticks([0, 1], list(NAMES.values()))
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(1.5, -0.6)
    ax.set_xlim(-2.4, 0.2)
    ax.set_xticks([-2, -1, 0], ["−2℃", "−1℃", "0"])
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.set_title("負荷を20%減らしたときの油温の変化")
    fig.tight_layout()
    save(fig, "response", out)


def fig_example(tests: dict[str, pd.DataFrame], out: Path) -> None:
    """24 時間先の予測例（2018-05-07 からの 1 週間、変圧器2）。

    要件:
        スライドを作る
        ちょっと「読み取れること」とか「そう考える理由」とか文体が柔らかすぎ。直してほしい
    """
    t = tests["ETTh2"]
    start = pd.Timestamp("2018-05-07")
    keep = (t["h"] == 24) & t["target"].between(start, start + pd.Timedelta(days=7))
    q = t[keep].set_index("target")
    fig, ax = plt.subplots(figsize=(11.6, 3.9))
    upper = q["pred_thermal"] + q["margin_pred_thermal"]
    ax.fill_between(q.index, q["pred_thermal"], upper, color="#cce3fd", label="上乗せする余裕")
    ax.plot(q["seasonal_naive"], color=BASE, lw=1.6, ls="--", label="前日同時刻")
    ax.plot(q["actual"], color=INK, label="実際の油温")
    ax.plot(q["pred_thermal"], color=MAIN, label="24時間前の予測")
    for day, text in [("2018-05-08", "誤差が大きい例"), ("2018-05-13", "急上昇を予測した例")]:
        s = q.loc[day, "actual"]
        ax.annotate(
            text,
            (s.idxmax(), s.max()),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
            color=INK,
        )
    days = pd.date_range(start, periods=7)
    ax.set_xticks(days, [f"{d.month}/{d.day}" for d in days])
    ax.set_ylim(20, 50)
    ax.set_title("変圧器2：油温 [℃]（2018年5月）")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    save(fig, "example", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("slides/figures"))
    parser.add_argument("--font-dir", type=Path, help="日本語の ttf があるフォルダ")
    args = parser.parse_args()
    setup(args.font_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tests = {name: read_test(name) for name in NAMES}
    summary = summarize(tests)
    summary.round(4).to_csv(RESULTS / "final_summary.csv", index=False)
    print(summary[summary["h"].isin(REPORT_H)].round(3).to_string(index=False))
    fig_profile(args.out_dir)
    fig_restart(args.out_dir)
    fig_mae(summary, args.out_dir)
    fig_sources(summary, args.out_dir)
    fig_margin(summary, args.out_dir)
    fig_coverage(tests, args.out_dir)
    fig_response(args.out_dir)
    fig_example(tests, args.out_dir)
