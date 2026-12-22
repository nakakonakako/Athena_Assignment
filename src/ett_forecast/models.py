"""起点からの変化量（ΔOT）を予測するモデル。"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 要件: モデリングへ進む
#   リポジトリ整えるのも並行してやって置いて
SEED = 0


class HorizonRidge:
    """予測先ごとに独立した Ridge 回帰。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "HorizonRidge":
        """予測先ごとに学習する。

        要件:
            モデリングへ進む
            リポジトリ整えるのも並行してやって置いて
        """
        self.models_ = {}
        for h, idx in x.groupby("h").groups.items():
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                Ridge(alpha=100.0),
            )
            self.models_[h] = model.fit(x.loc[idx], y.loc[idx])
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """予測先に対応するモデルで予測する。

        要件:
            モデリングへ進む
            リポジトリ整えるのも並行してやって置いて
        """
        out = pd.Series(np.nan, index=x.index)
        for h, idx in x.groupby("h").groups.items():
            out.loc[idx] = self.models_[h].predict(x.loc[idx])
        return out.to_numpy()


def make_lgbm() -> lgb.LGBMRegressor:
    """全予測先をまとめて学習する LightGBM を作る。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    return lgb.LGBMRegressor(
        objective="l1",
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=200,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_lambda=5.0,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=4,
        verbose=-1,
    )


def make_model(kind: str) -> HorizonRidge | lgb.LGBMRegressor:
    """名前からモデルを作る。

    要件:
        モデリングへ進む
        リポジトリ整えるのも並行してやって置いて
    """
    return {"ridge": HorizonRidge, "lgbm": make_lgbm}[kind]()
