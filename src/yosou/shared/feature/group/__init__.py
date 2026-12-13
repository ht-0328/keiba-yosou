"""特徴量のまとまり（設計書 09 の A〜N）ごとに1クラス。

| クラス | まとまり |
|---|---|
| ``RaceConditionFeatures`` | A. レースの条件（9個） |
| ``HorseFeatures`` | B. 馬のこと（9個） |
| ``PeopleFeatures`` | C. 騎手と調教師（6個） |
| ``PreviousRunFeatures`` | D. 前走（11個） |
| ``RecentFormFeatures`` | E. 近走のまとめ（10個） |
| ``AptitudeFeatures`` | F. この条件での経験（10個） |
| ``FieldComparisonFeatures`` | G. 同じレースの馬との比較（4個） |
| ``PedigreeFeatures`` | H. 血統（3個） |
| ``WorkoutFeatures`` | I. 調教（6個） |
| ``PopularityHistoryFeatures`` | J. 人気と人気の履歴（4個）。人気を使う予想だけが渡す |
| ``MarketFeatures`` | J. 市場の評価（4個）。オッズを使う予想だけが渡す |
| ``OddsFeatures`` | K. 単勝オッズから見た評価（3個）。人気を使う予想が、オッズも使うときに渡す |
| ``PeopleMarketFeatures`` | L. 騎手・調教師・血統の市場に対する成績（4個）。全頭の3着以内・穴馬・人気馬の予想が渡す |
| ``HorseAbilityFeatures`` | M. 馬の力の材料（202個。部品は ``feature/ability/``）。全頭の3着以内の予想の木曜（と前日）のモデルが渡す |
| ``GivenAbilityFeatures`` | M. 馬の力の材料を、同じレースで先に作ってある表から付ける（作り直さない）。人気馬の予想の当日の予測が、全頭の予想の材料を受け取るときに渡す |
| ``PoolSupportFeatures`` | N. 券種ごとのオッズから見た支持（6個）。全頭の3着以内の予想の当日のモデルが渡す |
| ``PaceForecastFeatures`` | P. 展開の予想の結果（20個。部品は ``feature/pace_forecast/``）。研究で比べるための材料 |
| ``HeadToHeadRatingFeatures`` | O. 対戦レーティング（7個。部品は ``feature/head_to_head/``）。全頭の3着以内の予想で、採用の基準を満たした時点のモデルが渡す |
| ``FinishPowerFeatures`` | Q. 勝ち切る材料（10個）。全頭の予想の当日の1着のモデルだけが使う（3着以内のモデルには渡さない） |

``POPULARITY_RANK`` は特徴量「人気順位」、``WIN_ODDS`` は「単勝オッズ」の名前。予測の結果の表にも出すので、外にも見せる。
"""

from .aptitude_features import AptitudeFeatures
from .field_comparison_features import FieldComparisonFeatures
from .finish_power_features import FinishPowerFeatures
from .given_ability_features import GivenAbilityFeatures
from .head_to_head_rating_features import HeadToHeadRatingFeatures
from .horse_ability_features import HorseAbilityFeatures
from .horse_features import HorseFeatures
from .market_features import MARKET_WIN_RATE, MarketFeatures
from .pace_forecast_features import PaceForecastFeatures
from .odds_features import WIN_ODDS, OddsFeatures
from .pedigree_features import PedigreeFeatures
from .people_features import PeopleFeatures
from .people_market_features import PEOPLE_MARKET_COLUMNS, PeopleMarketFeatures
from .pool_support_features import PoolSupportFeatures
from .popularity_history_features import POPULARITY_RANK, PopularityHistoryFeatures
from .previous_run_features import PreviousRunFeatures
from .race_condition_features import RaceConditionFeatures
from .recent_form_features import RecentFormFeatures
from .workout_features import WorkoutFeatures

__all__ = [
    "RaceConditionFeatures", "HorseFeatures", "PeopleFeatures", "PreviousRunFeatures",
    "RecentFormFeatures", "AptitudeFeatures", "FieldComparisonFeatures", "PedigreeFeatures",
    "WorkoutFeatures", "PopularityHistoryFeatures", "POPULARITY_RANK",
    "MarketFeatures", "OddsFeatures", "WIN_ODDS", "MARKET_WIN_RATE",
    "PeopleMarketFeatures", "PEOPLE_MARKET_COLUMNS", "HorseAbilityFeatures", "PoolSupportFeatures",
    "HeadToHeadRatingFeatures", "PaceForecastFeatures", "FinishPowerFeatures", "GivenAbilityFeatures",
]
