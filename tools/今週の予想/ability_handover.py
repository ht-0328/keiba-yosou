"""全頭の当日の予想が作った馬の力の材料を、危険な人気馬の判定に渡す表にする。"""

from __future__ import annotations

import pandas as pd

from yosou.favorites_out_of_top3.dataset import RACE_DAY_ABILITY_NAMES
from yosou.shared.dataset import column_names as ids
from yosou.shared.feature import PredictionTiming
from yosou.shared.feature.group.given_ability_features import HORSE_KEY
from yosou.shared.workflow import ExplainedPrediction


class AbilityHandover:
    """全頭の当日の予想（``FormAptitudePrediction.explain``）の特徴量から、馬の力の材料（M）の表を取り出す。

    危険な人気馬の当日のモデルは、全頭の当日の予想と同じ M を材料にする。M は過去の全出走から作るので1レースでも時間がかかり、
    同じレース・同じ時点なら値は同じなので、作り直さずに全頭の予想の値を渡す（通知が発走に間に合うように）。
    渡せないとき（当日でない・券種のオッズが無く M を使わないモデルで予測した）は None で、``DangerFinder`` が自分で作る。
    表は1行 = 1頭で、列は馬（``HORSE_KEY``）と ``RACE_DAY_ABILITY_NAMES``。
    """

    def table(self, explained: ExplainedPrediction) -> pd.DataFrame | None:
        if explained.timing is not PredictionTiming.RACE_DAY:
            return None
        names = list(RACE_DAY_ABILITY_NAMES)
        if not set(names) <= set(explained.features.columns):
            return None
        horses = explained.table[ids.HORSE_ID].astype(str).rename(HORSE_KEY)
        return pd.concat([horses, explained.features[names]], axis=1).reset_index(drop=True)
