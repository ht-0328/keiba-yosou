"""時点ごとの学習データで、人気帯ごとに学習する。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from yosou.shared.dataset import DatasetBuilder, TrainingData, TrainingPeriod
from yosou.shared.evaluation import TrainingReport
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import SegmentedTraining

from .model_segments import SEGMENTS


class TimedTraining:
    """時点ごとに別の学習データ（``builders``。時点 → ``DatasetBuilder``）を作り、人気帯ごとに学習して保存する。

    前日のモデルと当日のモデルは特徴量の一覧が違う（当日だけ N と M を足す）ので、学習データを時点ごとに作る。
    学習と保存は時点ごとの ``SegmentedTraining`` に任せる（置き場所は ``<root>/<人気帯>/<時点>/``）。
    """

    def __init__(self, builders: Mapping[PredictionTiming, DatasetBuilder], period: TrainingPeriod, root: Path,
                 defaults_path: Path) -> None:
        self._trainings = {
            timing: SegmentedTraining(SEGMENTS, builder, period, root, (timing,), defaults_path)
            for timing, builder in builders.items()
        }

    def read_training_data(self) -> dict[PredictionTiming, TrainingData]:
        """時点 → 元DB から作った学習データ。この段だけが元DB を使う。"""
        return {timing: training.read_training_data() for timing, training in self._trainings.items()}

    def train(self, training_data: Mapping[PredictionTiming, TrainingData],
              settings_path: Path | None) -> dict[PredictionTiming, list[tuple[str, TrainingReport]]]:
        """時点 →（人気帯, 学習の結果）の並び。"""
        return {timing: training.train(training_data[timing], settings_path) for timing, training in self._trainings.items()}
