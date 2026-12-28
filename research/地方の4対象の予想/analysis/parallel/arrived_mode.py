"""「届いた分」の版で判断を作るときの段取り。どの対象の decide_<対象>.py も、同じ形で使う。

    decide_<対象>.py --arrived 10 --month 2026-12        # arrived_decide.py が、対象・買う時刻・月ごとに、別のプロセスで流す

- 判断するのは、作業/届いた分.parquet（arrived_find.py が書く）にある、その対象・その買う時刻・その月のレースだけ。
  月ごとに分けるのは、月ごとに学び直すモデルが、前の月のレースの断面の差し替えに引きずられないようにするため（モデルは、決めた方式と同じものになる）。
- 断面を読む所（odds._raw）を、届いていた発表のものに差し替える（arrived_odds.py）。形（モデルと線・買い目の作り方）は、決めた方式の K14・K12 のまま。
- 記録は、方式の名前に「（届いた分）」を付け、分前を買う時刻（10・8）にして、作業/判断/ に書く。届いていた発表が分からないレースは、買い目の無い行にする。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import places
import arrived
import decision
import odds
import record_files
from arrived_odds import ArrivedOdds

FLAG, MONTH = "--arrived", "--month"


@dataclass(frozen=True)
class ArrivedMode:
    target: str
    buy: int                    # 買う時刻（発走の何分前か）
    month: str                  # 判断するレースの月（YYYY-MM）
    rows: pd.DataFrame          # これから判断するレース（arrived_find.TABLE_COLUMNS の列）

    @classmethod
    def read(cls, words: Sequence[str], target: str, path: Path = arrived.TABLE) -> "ArrivedMode | None":
        """起動の引数に --arrived があれば、その版の段取り。無ければ None（ふつうの決めた方式の段）。"""
        if FLAG not in words:
            return None
        buy, month = int(words[words.index(FLAG) + 1]), words[words.index(MONTH) + 1]
        table = pd.read_parquet(path)
        rows = table[(table["target"] == target) & (table["buy"] == buy) & (table["date"].str[:7] == month)]
        return cls(target, buy, month, rows.reset_index(drop=True))

    @property
    def model(self) -> int:
        """使う形（決めた方式の何分前の形か）。"""
        return arrived.MODEL_OF[self.buy]

    @property
    def name(self) -> str:
        """候補の失敗を残すときの名前。"""
        return f"{self.target}（届いた分・{self.buy}分前）"

    def install(self) -> None:
        """このプロセスの、買う時刻の断面を読む所を差し替える。"""
        odds._raw = ArrivedOdds(odds._raw, self.rows, self.model, self.buy)

    def unknown(self) -> dict[str, str]:
        """届いていた発表が分からないレース → 理由。"""
        lost = self.rows[~self.rows["known"]]
        return dict(zip(lost["race_id"], lost["reason"]))

    def south_arrivals(self) -> dict[str, tuple[int, int]]:
        """南関東の表を作る部品（south_deck.make）に渡す形: race_id → （届いていた発表の時刻, 買う時刻の分）。"""
        found = self.rows[self.rows["known"]]
        return {race: (int(at), self.buy) for race, at in zip(found["race_id"], found["at"])}

    def save(self, method: str, made: Iterable[decision.Decision], missing: Mapping[str, str]) -> None:
        """その方式の判断のうち、これから判断するレースの分だけを、届いた分の版の名前で書く。"""
        races, unknown = set(self.rows["race_id"]), self.unknown()
        kept = [one for one in made if one.race_id in races and one.race_id not in unknown]
        reasons = {race: reason for race, reason in dict(missing).items() if race in races} | unknown
        record_files.save(method + arrived.SUFFIX, self.target, self.buy, kept, reasons, only=races)

    def save_as(self, method: str, target: str, minutes: int, made: Iterable[decision.Decision], missing: Mapping[str, str]) -> None:
        """候補を記録する部品（live_candidates.record）に渡す形。"""
        self.save(method, made, missing)
