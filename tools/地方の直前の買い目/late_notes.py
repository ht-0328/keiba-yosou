"""直前の買い目と一緒に残す記録（買い目は変えない）: 入力・目的ごとの候補・モデルの組ごとの判断。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_INPUTS, _CANDIDATES, _JUDGMENTS = "入力", "候補", "モデルの組ごとの判断"


@dataclass(frozen=True)
class LateNotes:
    """どれも、あとで成績を数えるための記録で、印と買い目には使わない。中身は JSON にそのまま書ける辞書（数は丸めてある）。

    - ``inputs``: 買い目を決めた入力。オッズの断面の発表月日時分・馬の顔ぶれ（``LateField``）・馬ごとの単勝オッズ・人気・確率
      （モデルの出した値と、レース全体でそろえた値 ``RaceCalibration``）。``LateInputRows``。
    - ``candidates``: 目的ごとの候補（勝ち候補・穴の入着候補・購入軸）と、比べる相手（同じ条件の人気最上位）。``LateCandidates``。
    - ``judgments``: モデルの組ごとの判断（軸・型・線までの差・見送りの理由）と、そろったか。``LateSeedJudgments``。
    無いものは None（材料不足で型を決められなかったレースは ``inputs`` の顔ぶれだけ）。
    """

    inputs: dict[str, Any] | None = None
    candidates: dict[str, Any] | None = None
    judgments: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        found = {_INPUTS: self.inputs, _CANDIDATES: self.candidates, _JUDGMENTS: self.judgments}
        return {name: value for name, value in found.items() if value is not None}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> LateNotes | None:
        """ファイルの辞書から。3つとも無ければ（前の版で書いたファイル）None。"""
        if not any(name in body for name in (_INPUTS, _CANDIDATES, _JUDGMENTS)):
            return None
        return cls(body.get(_INPUTS), body.get(_CANDIDATES), body.get(_JUDGMENTS))
