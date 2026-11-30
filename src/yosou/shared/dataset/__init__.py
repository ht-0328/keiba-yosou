"""学習データ・予測用データを作る（設計書 06 の図1・08・10）。

| クラス | 仕事 |
|---|---|
| ``DatasetBuilder`` | 入口（1行 = 1頭）。学習データか予測用データを作る。下のクラスを順に呼ぶだけ |
| ``RaceDatasetBuilder`` | 入口（1行 = 1レース）。1頭ごとの特徴量をレース単位に集約して作る（荒れ具合の設計書 04 の 1） |
| ``TrainingData``・``PredictionData`` | 学習データ・予測用データの表 |
| ``HistoryRecordsLoader`` | 学習用に、ある日以降の全部の出走の記録を集める |
| ``RaceRecordsLoader`` | 予測用に、1レースの出走馬の記録を集める（速報を反映し、渡された人気・オッズを当てる） |
| ``EntryRecordsLoader`` | リポジトリを順に呼んで、対象の出走の記録を集める |
| ``AbilitySourcesLoader`` | 馬の力の材料（まとまり M）の元の記録を集める。近走と適性の予想の木曜・前日のモデルが使う |
| ``PoolProbabilityLoader`` | 券種ごとのオッズから見た馬ごとの確率を、6つの券種ぶん1つの表にする。近走と適性の予想の当日版（まとまり N）と custom_binary が使う |
| ``DistanceChangeRecordsLoader`` | 距離の変更の傾向（まとまり R）を、対象の出走と過去の出走の2つのリポジトリから読んで数える |
| ``FinishRecordsLoader`` | 勝ち切る材料（まとまり Q）の元の記録を、馬と人の2つのリポジトリから読んで1つの表にする。近走と適性の予想の当日版（1着のモデル）が使う |
| ``AnnouncedWeightApplier`` | 速報の馬体重を、出走の行に反映する |
| ``AnnouncedOddsApplier`` | 予測に使う単勝オッズ（手で渡したものか、締め切り前のもの）を、出走の行に反映する |
| ``ScratchApplier`` | 速報の出走取消・競走除外を、出走の行に反映する |
| ``FlatRunnerFilter`` | 障害レースと、出走しなかった馬の行を除く（どの予想でも同じ決まり） |
| ``SampleSelector`` | 入れる行の選び方の決まり（インターフェース）。守るクラスは予想ごとに作る |
| ``TargetLabeler`` | 目的変数の付け方の決まり（インターフェース。1頭ごと）。守るクラスは予想ごとに作る |
| ``TargetBaseline`` | 目的変数の基準（ロジット）の作り方の決まり（インターフェース）。渡すと、モデルは基準からの上げ下げを学ぶ |
| ``BaselineLogit`` | 目的変数の基準（ロジット）の値と、それが分かる最初の時点 |
| ``Top3Baseline`` | 3着以内の基準 = オッズから見た3着以内率（Harville の式）。近走と適性の予想と穴馬の予想が使う |
| ``WinBaseline`` | 1着の基準 = オッズから見た勝率。近走と適性の予想の1着のモデルが使う |
| ``RaceResultSource`` | レースごとの結果の読み方の決まり（インターフェース）。荒れ具合は払戻、展開は前半・後半タイムと基準 |
| ``RaceTargetLabeler`` | 目的変数の付け方の決まり（インターフェース。レース単位。列は複数でよい） |
| ``Top3TargetBuilder`` | 目的変数「3着以内なら 1」（「1着」「複勝的中」の列も付ける）。近走と適性の予想と穴馬の予想が使う |
| ``RaceResultSummary`` | 出走の行から、レースごとの結果（勝ち馬の人気・1番人気の着順とオッズ など）をまとめる。評価用の列 |
| ``PopularityInput`` | 利用者が ``--pops`` で渡した「馬番（木曜は馬名）→ 人気」を表す値 |
| ``PopularityApplier`` | 予測に使う人気を決める（渡された人気 → 締め切り前のオッズ → 元DB の人気）。人気を使う予想が使う |
| ``OddsInput`` | 利用者が ``--odds`` で渡した「馬番 → 単勝オッズ」を表す値 |
| ``OddsResolver`` | 予測に使う単勝オッズを決める（渡されたオッズ → 締め切り前のオッズ → 元DB のオッズ）。オッズを使う予想が使う |
| ``RunnerSelector`` | 入れる行を選ぶ（障害・取消を除く、学習データの始まり以降）。出走した全頭を入れる予想（中央・地方の近走と適性）が使う |
| ``PoolAvailability`` | 予測するレースの券種のオッズがあるかを確かめる |
| ``PoolOddsUnused`` | 券種のオッズがあっても無いものとして扱う（``PoolAvailability`` の代わりに渡すと、当日の予測がいつも N を使わないモデルになる） |
| ``PoolFreeData`` | 学習データ・予測用データから N（券種ごとのオッズから見た支持）を外す（当日に券種のオッズが無いときのモデル） |
| ``PoolFreeRows`` | 学習データの行ごとに、そのレースの券種のオッズが無いか（券種オッズなしのモデルで予測する行か）を答える（テスト期間の確かめ） |
| ``FinishPowerFreeData`` | 学習データ・予測用データから Q（勝ち切る材料）を外す（3着以内のモデルに渡すとき。Q は1着のモデルだけが使う） |
| ``WinTargetData`` | 学習データ・予測用データを1着のモデル用に持ち替える（目的変数を「1着」に、基準をオッズから見た勝率に） |
| ``PaceAttachment`` | 学習データ・予測用データに、展開の予想の結果（まとまり P）の 20列を足す（中央の木曜のモデル） |
| ``RequiredInfoCheck`` | 予測に要る情報（馬番・馬場状態・馬体重・オッズ など）が DB にあるかを確かめる |
| ``FieldOddsCheck`` | 前日以降の予測で、全頭の単勝オッズがそろっているかを確かめる（レース単位の予想が使う） |
| ``TrainingRows``・``AllRows`` | 作った学習データから学ぶ行だけを残す決まり（インターフェース）と、全部の行を残す既定。荒れる前提で着順を予想は、荒れたレースの行だけを残す |
| ``TrainingPeriod`` | 学習データの期間（ウォームアップ・学習・検証・テストの始まりの日） |
| ``PeriodSplitter``・``SplitData`` | 学習データを時期で、学習・検証・テストに分ける |

列の名前（レースID・確定着順 など）は ``column_names.py``。予想ごとに違う目的変数の列の名前は、ここには無い
（3着以内・1着だけは ``Top3TargetBuilder`` と一緒に ``top3_target_builder.py`` にある）。
多頭数とみなす出走頭数（``LARGE_FIELD_FROM``）は ``field_size_rule.py``。
今のモデル（予想「近走と適性から3着以内を予想」）の ``DatasetBuilder`` の組み立ての関数（``dataset_builder()``・``pool_dataset_builder()``・
``race_day_dataset_builder()``・``ability_dataset_builder()``）と学習データの始まり（``ABILITY_TRAIN_FIRST_DAY``）は ``form_aptitude_assembly.py``
（今のモデルのコマンド・道具「今週の予想」・WIN5 の予想が同じ組み立てを使うので、ここに置く。名前が一般的なので、ここからは外に出さない）。
"""

from .column_names import (
    FAVORITE_FINISH,
    FAVORITE_ODDS,
    FIELD_SIZE,
    HORSE_ID,
    HORSE_NAME,
    HORSE_NO,
    RACE_DATE,
    RACE_ID,
    RACE_NO,
    TOP3_POPULARITY_SUM,
    UPPER_MAX_ODDS,
    VENUE,
    WINNER_POPULARITY,
)
from .ability_sources_loader import HISTORY_FIRST_DAY, AbilitySourcesLoader
from .distance_change_records_loader import DISTANCE_CHANGE_KEY, DistanceChangeRecordsLoader
from .finish_records_loader import FinishRecordsLoader
from .baseline_logit import BaselineLogit
from .dataset_builder import DatasetBuilder
from .field_odds_check import FieldOddsCheck
from .field_size_rule import LARGE_FIELD_FROM
from .flat_runner_filter import JUMP, FlatRunnerFilter
from .history_records_loader import HistoryRecordsLoader
from .odds_input import OddsInput
from .odds_resolver import OddsResolver
from .pace_attachment import PaceAttachment
from .period_splitter import PeriodSplitter
from .pool_availability import PoolAvailability
from .pool_free_data import PoolFreeData
from .pool_free_rows import PoolFreeRows
from .pool_odds_unused import PoolOddsUnused
from .pool_probability_loader import POOL_KEY, PoolProbabilityLoader
from .popularity_applier import PopularityApplier
from .popularity_input import PopularityInput
from .prediction_data import PredictionData
from .race_dataset_builder import RaceDatasetBuilder
from .race_records_loader import RaceRecordsLoader
from .race_result_source import RaceResultSource
from .race_result_summary import RaceResultSummary
from .race_target_labeler import RaceTargetLabeler
from .required_info_check import RequiredInfoCheck
from .runner_selector import RunnerSelector
from .sample_selector import SampleSelector
from .split_data import SplitData
from .target_baseline import TargetBaseline
from .target_labeler import TargetLabeler
from .top3_baseline import Top3Baseline
from .top3_target_builder import PLACE_HIT, TOP3, WIN, Top3TargetBuilder
from .win_baseline import WinBaseline
from .win_target_data import WinTargetData
from .finish_power_free_data import FinishPowerFreeData
from .training_data import BINARY_LABELS, TrainingData
from .training_rows import TrainingRows
from .all_rows import AllRows
from .rows_until import RowsUntil
from .training_period import (
    DEFAULT_TEST_FIRST_DAY,
    DEFAULT_TRAIN_FIRST_DAY,
    DEFAULT_VALID_FIRST_DAY,
    TrainingPeriod,
)

__all__ = [
    "DatasetBuilder", "RaceDatasetBuilder", "TrainingData", "BINARY_LABELS", "PredictionData", "TrainingRows", "AllRows", "RowsUntil",
    "TrainingPeriod", "PeriodSplitter", "SplitData",
    "HistoryRecordsLoader", "RaceRecordsLoader", "AbilitySourcesLoader", "HISTORY_FIRST_DAY", "FinishRecordsLoader",
    "DistanceChangeRecordsLoader", "DISTANCE_CHANGE_KEY",
    "PoolProbabilityLoader", "POOL_KEY", "SampleSelector", "TargetLabeler", "RaceTargetLabeler",
    "Top3TargetBuilder", "TOP3", "WIN", "PLACE_HIT", "RaceResultSummary", "RaceResultSource",
    "TargetBaseline", "BaselineLogit", "Top3Baseline",
    "WinBaseline",
    "PopularityInput", "PopularityApplier", "OddsInput", "OddsResolver",
    "RunnerSelector", "PoolAvailability", "PoolOddsUnused", "PoolFreeData", "PoolFreeRows", "FinishPowerFreeData", "WinTargetData",
    "PaceAttachment",
    "RequiredInfoCheck", "FieldOddsCheck", "FlatRunnerFilter", "JUMP", "LARGE_FIELD_FROM",
    "DEFAULT_TRAIN_FIRST_DAY", "DEFAULT_VALID_FIRST_DAY", "DEFAULT_TEST_FIRST_DAY",
    "RACE_ID", "RACE_DATE", "HORSE_ID", "HORSE_NO", "HORSE_NAME", "VENUE", "RACE_NO",
    "WINNER_POPULARITY", "TOP3_POPULARITY_SUM", "FAVORITE_FINISH", "FAVORITE_ODDS", "UPPER_MAX_ODDS", "FIELD_SIZE",
]
