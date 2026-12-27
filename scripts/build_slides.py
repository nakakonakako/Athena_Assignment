"""slides/poc_report.html を PDF にする。数値表は集計結果から埋め込む。"""

import argparse
import subprocess
from pathlib import Path

import pandas as pd

# 要件: スライドを作る
SLIDES = Path("slides").resolve()
NAMES = {"ETTh1": "変圧器1", "ETTh2": "変圧器2"}


def summary_table() -> str:
    """最終モデルの数値を HTML の表にする。

    要件:
        スライドを作る
    """
    s = pd.read_csv("outputs/results/final_summary.csv")
    head = ["", "予測先", "MAE：単純予測", "MAE：モデル", "改善", "余裕：単純予測", "余裕：モデル"]
    rows = ["<tr>" + "".join(f"<th>{h}</th>" for h in [*head, "収まった割合"]) + "</tr>"]
    for r in s[s["h"].isin([1, 3, 6, 12, 24])].itertuples():
        cells = [
            NAMES[r.data],
            f"{r.h}時間",
            f"{r.naive_mae:.2f}",
            f"{r.model_mae:.2f}",
            f"−{1 - r.model_mae / r.naive_mae:.0%}",
            f"{r.naive_margin:.1f}",
            f"{r.model_margin:.1f}",
            f"{r.coverage:.1%}",
        ]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    style = "<style>.num td { padding-top:5px; padding-bottom:5px; font-size:18px; }</style>"
    return f'{style}<table class="num">{"".join(rows)}</table>'


def font_css(font_dir: Path | None) -> str:
    """指定したフォルダのフォントを読み込む CSS を返す。

    要件:
        スライドを作る
    """
    if font_dir is None:
        return ""
    faces = [
        f'@font-face {{ font-family:"Slide Sans JP"; font-weight:{weight};'
        f' src:url("{(font_dir / f"SlideSansJP-{name}.ttf").resolve().as_uri()}"); }}'
        for name, weight in (("Regular", 400), ("Bold", 700))
    ]
    return "<style>" + "".join(faces) + "</style>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", required=True, help="Chrome / Chromium の実行ファイル")
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()
    html = (SLIDES / "poc_report.html").read_text()
    html = html.replace("<!-- SUMMARY_TABLE -->", summary_table())
    html = html.replace("</head>", font_css(args.font_dir) + "</head>")
    built = SLIDES / "_build.html"
    built.write_text(html)
    try:
        subprocess.run(
            [
                args.chrome,
                "--headless",
                "--no-pdf-header-footer",
                "--allow-file-access-from-files",
                "--virtual-time-budget=10000",
                f"--print-to-pdf={SLIDES / 'poc_report.pdf'}",
                built.as_uri(),
            ],
            check=True,
        )
    finally:
        built.unlink()
