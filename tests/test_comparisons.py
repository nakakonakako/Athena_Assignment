"""追加の比較スクリプトに先読みがないことを確認するテスト。"""

import compare_forecast_blend as blend
import compare_margins as margins
import compare_surge as surge
import numpy as np
import pandas as pd
import pytest

# 要件: まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
CUT = 24 * 20
CUT_MONTH = pd.Timestamp("2017-04-01")


@pytest.fixture
def predictions() -> pd.DataFrame:
    """乱数の実測と予測。

    要件:
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    rng = np.random.default_rng(0)
    origin = pd.date_range("2017-01-01", "2017-04-30 23:00", freq="h")
    parts = [
        pd.DataFrame({"origin": origin, "target": origin + pd.Timedelta(hours=h), "h": h})
        for h in surge.HORIZONS
    ]
    p = pd.concat(parts, ignore_index=True)
    p["actual"], p["pred"] = rng.normal(20, 2, (2, len(p)))
    p[margins.INPUTS] = rng.normal(0, 1, (len(p), len(margins.INPUTS)))
    return p


@pytest.mark.parametrize("h", [1, 6, 24])
def test_temp_inputs_do_not_see_future(h: int) -> None:
    """自作の気温予測は、起点までの気象と、対象時刻までの予報だけを使う。

    要件:
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-01", periods=24 * 40, freq="h")
    names = ["temp", "humidity", "wind", "solar"]
    weather = pd.DataFrame(rng.random((len(idx), 4)), index=idx, columns=names)
    cols = [f"{c}_day1" for c in ("temp", "humidity", "wind", "cloud")]
    forecast = pd.DataFrame(rng.random((len(idx), 4)), index=idx, columns=cols)
    before = blend.temp_inputs(weather, forecast, h, True).iloc[CUT]
    weather.iloc[CUT + 1 :] += 100
    forecast.iloc[CUT + h + 1 :] += 100
    after = blend.temp_inputs(weather, forecast, h, True).iloc[CUT]
    pd.testing.assert_series_equal(before, after)


def test_recent_correction_uses_only_known_errors(predictions: pd.DataFrame) -> None:
    """直前の外れによる補正は、起点より後の実測に影響されない。

    要件:
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    cut = CUT_MONTH + pd.Timedelta(days=10)
    months = pd.DatetimeIndex([CUT_MONTH])
    before = surge.correct_by_recent(predictions, "pred", months)
    changed = predictions.copy()
    changed.loc[changed["target"] > cut, "actual"] += 100
    after = surge.correct_by_recent(changed, "pred", months)
    known = predictions["origin"] <= cut
    assert not before.equals(predictions["pred"])
    pd.testing.assert_series_equal(before[known], after[known])


def test_difficulty_margin_uses_only_past(predictions: pd.DataFrame) -> None:
    """難しさ別の余裕は、対象月以降の実測に影響されない。

    要件:
        まあ内容はこんな感じでいいと思う多分。あとコードのリファクタリングとかミスとかあればチェックしてほしいのと、スライドの冗長な部分は削ったほうがいいかな多分。何ページまでとか決まってたっけ
    """
    g = predictions[predictions["h"] == 24].copy()
    g["error"] = g["actual"] - g["pred"]
    before = margins.difficulty_margin(g, CUT_MONTH)
    g.loc[g["target"] >= CUT_MONTH, "error"] += 100
    pd.testing.assert_frame_equal(before, margins.difficulty_margin(g, CUT_MONTH))
