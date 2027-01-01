"""研究が固定したモデルと重みで、材料の表から馬ごとの段ごとの点数（s1・s2・s3）を出す。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

#: 研究「帯狙いの検証2027」が固定した値の既定の置き場所と、その中の値の表。
DEFAULT_VALUES = Path(__file__).resolve().parents[2] / "reports" / "帯狙い" / "2027検証" / "固定した値"
MANIFEST = "固定した値.json"
#: 段ごとの点数の列（1着・2着・3着の段）。
STAGE_COLUMNS = ("s1", "s2", "s3")
_TEXT_TYPES = ("str", "object", "string")


class StageScorer:
    """``folder`` は固定した値の置き場所（``固定した値.json`` とモデルのファイル。研究の ``forward_freeze.py`` が作る）。

    ``score`` は、材料の表（本番の当日のモデルの学習用の表と同じ材料。1行 = 1頭）から、列 s1・s2・s3 の表を返す（index は材料の表と同じ）。
    点数は、系統ごとのモデル（1着用と3着以内用の 10個）が出す「市場に対する倍率の対数」に、段ごとの固定の重みを掛けて足したもの。
    そのレースのオッズは使わない（モデルに渡す材料にオッズの列が無い）。
    ``year`` 用のモデルが無いとき、材料の列が足りないときは ``LookupError``（年が替わったら、研究で次の年のモデルを固定する）。
    """

    def __init__(self, folder: Path = DEFAULT_VALUES) -> None:
        self._folder = Path(folder)
        self._values: dict[str, Any] | None = None

    def score(self, features: pd.DataFrame, year: int) -> pd.DataFrame:
        values = self._load()
        models = values["モデル"].get(str(year))
        if models is None:
            raise LookupError(f"{year}年用のモデルが固定されていない: {self._folder}")
        table = self._inputs(features, values["材料の列"])
        raw = np.column_stack([self._predict(table, models[name]) for name in values["点数の元の列"]])
        weights = values["段ごとの点数の重み"]
        return pd.DataFrame({stage: raw @ np.asarray(weights[stage][1:]) for stage in STAGE_COLUMNS}, index=features.index)

    def _load(self) -> dict[str, Any]:
        if self._values is None:
            path = self._folder / MANIFEST
            if not path.is_file():
                raise LookupError(f"固定した値が無い: {path}")
            self._values = json.loads(path.read_text(encoding="utf-8"))
        return self._values

    @staticmethod
    def _inputs(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """モデルに渡す形にする（学習のときの列だけを同じ並びで。文字の列は種類の列に直す。知らない種類は欠けた値として扱われる）。"""
        missing = [name for name in columns if name not in features.columns]
        if missing:
            raise LookupError(f"材料の表に列が足りない: {missing[:5]}（ほか {max(len(missing) - 5, 0)}）")
        table = features[columns].copy()
        for name in table.columns[table.dtypes.astype(str).isin(_TEXT_TYPES)]:
            table[name] = table[name].astype("category")
        return table

    def _predict(self, table: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
        booster = lgb.Booster(model_str=(self._folder / model["ファイル"]).read_text(encoding="utf-8"))
        return booster.predict(table[model["列"]], raw_score=True)
