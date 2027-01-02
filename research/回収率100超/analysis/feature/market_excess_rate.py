"""騎手・調教師・血統を「市場の期待をどれだけ上回ったか」の数値にする。"""

from __future__ import annotations

import pandas as pd


class MarketExcessRate:
    """ある区分（騎手・調教師・父・母父）が、市場の期待をどれだけ上回ってきたかを1つの数値にする。

    騎手コードをそのままカテゴリ特徴量として渡すと、モデルは名前を覚えるだけになり、
    学習データの当たり具合は上がるのに、新しい年では効かなくなる（実測でログ損失が悪化した）。

    代わりに「その騎手が乗った馬は、市場が付けた確率より実際にどれだけ多く来たか」を数値にする。
    市場の確率をあらかじめ引いてあるので、残るのは市場が見落としている分だけになる。
    これは「人・血統を特徴量から外す」のではなく、**表し方を変える**ということである。

    前の開催日までの結果だけを使う。行の順（レース番号・馬番）で前の行まで足すと、同じレースに同じ調教師や同じ父の馬が
    いるときに、買う時点では分からない、そのレースの別の馬の結果が入る。
    出走数の少ない区分は値が暴れるので、``shrink`` の分だけ 0 に引き寄せる。
    """

    def __init__(self, shrink: float = 200.0) -> None:
        self._shrink = shrink

    def build(self, frame: pd.DataFrame, group_column: str, actual_column: str,
              expected_column: str) -> pd.Series:
        """``group_column`` ごとの、前の開催日までの「実際 − 市場の期待」の平均。

        ``frame`` は ``race_date`` を持つ表。
        ``actual_column`` は結果（3着以内なら 1）、``expected_column`` は市場が付けた確率。
        """
        keys = [group_column, "race_date"]
        daily = frame.groupby(keys, observed=True).agg(
            actual=(actual_column, "sum"), expected=(expected_column, "sum"), runs=(actual_column, "size"))
        # 累計を1日ずらして、前の開催日までの合計にする（累計からその日の分を引くと、小数の丸めの誤差にその日の値が残る）
        groups = daily.index.get_level_values(group_column)
        before = daily.groupby(groups, observed=True).cumsum().groupby(groups, observed=True).shift(1).fillna(0.0)
        excess = (before["actual"] - before["expected"]) / (before["runs"] + self._shrink)
        return pd.Series(excess.reindex(pd.MultiIndex.from_frame(frame[keys])).to_numpy(), index=frame.index)
