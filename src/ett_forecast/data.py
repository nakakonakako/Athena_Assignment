"""ETT データの読み込みと品質処理。"""

from pathlib import Path

import numpy as np
import pandas as pd

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
LOADS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
FROZEN_LOAD_HOURS = 24
FROZEN_OT_HOURS = 12


def load_raw(path: str | Path) -> pd.DataFrame:
    """CSV を読み込み、時刻を index にする。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if not (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("1 時間間隔のデータではありません")
    return df


def load_external(
    name: str, kind: str = "weather", root: str | Path = "data/external"
) -> pd.DataFrame:
    """外部の時間別データ（kind は weather、weather_extra、forecast）を読み込む。

    要件:
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    path = Path(root) / f"{kind}_{name}.csv"
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """補完値・固着値を欠損にする。過去の値だけで判定し、先読みを避ける。

    - 毎月 31 日は全列が 24 時間一定（補完値）なので、全列を欠損にする
    - 0 以外の同じ負荷が 24 時間以上続いたら、24 時間目以降を欠損にする
    - 同じ OT が 12 時間以上続いたら、12 時間目以降を欠損にする
    - 負荷がすべて 0 の停止区間は、OT が実際に応答しているので残す

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    df = raw.copy()
    for col in df.columns:
        run_id = (raw[col] != raw[col].shift()).cumsum()
        run_len = raw.groupby(run_id).cumcount() + 1
        if col == "OT":
            frozen = run_len >= FROZEN_OT_HOURS
        else:
            frozen = (run_len >= FROZEN_LOAD_HOURS) & (raw[col] != 0)
        df.loc[frozen, col] = np.nan
    df.loc[df.index.day == 31] = np.nan
    return df
