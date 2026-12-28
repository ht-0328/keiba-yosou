"""発走前のオッズの記録の置き場をまとめて引く部品。レースを渡すと、発走の何分前に、どんなオッズが見えていたかを返す（読むだけ。NV-Link は使わない）。

    shelf = RecordShelf()
    seen = shelf.seen("2026122844140301", post, (14, 12))           # {14: OddsBoard, 12: OddsBoard}。無ければ入らない。post は発走（開催日の 0 時からの分）
    seen[14].table("枠単")                                          # a・b・c・odds・odds_high・rank・state
    seen[14].slip("枠単").at                                        # 発表時刻

置き場は3つ。同じ発表分はどこから読んでも中身が同じなので、1つにまとめる。
- 記録: reports/地方のオッズの記録/<開催日>/（発走の 30 分前から何度も取る。ばんえいの分があるのは、開催日 20261229 から）
- 通知の写し: reports/地方のオッズの記録/通知が取った分の写し/（通知が発走 10 分前に取った分。1レースに1つ。2026-11-03 から）
- NV-Link の置き場: 通知や記録が最後に取った分が1つだけ残る。写しの後の日と、記録に入る前のばんえいは、ここにしか無い

前の日の発売の分は、提供元が発表の日付を開催日にしていることがある（朝に取ったのに、発表が夜の時刻になる）。取った時刻より先の発表は、前の日の分として1日戻す。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pool_paths  # noqa: F401
import base
import raw_odds
from pool_board import OddsBoard
from pool_record import RecordFile
from pool_slip import OddsSlip

ROOT = base.PROJECT / "reports" / "地方のオッズの記録"
COPIES = ROOT / "通知が取った分の写し"
#: 全券種の速報オッズと、時系列（単勝・複勝・枠連の 0B41 と、馬連の 0B42。要求キーは回と日目の無い 12 けた）。
ALL_TICKETS, HISTORY = "0B30", ("0B41", "0B42")
CONFIRMED = ("4", "5")
#: 発走前に何度も取る記録を始めた開催日。
FIRST_DAY = "20261228"
DAY = 1440
#: 発表と、手元の時計のずれの許し（分）。
CLOCK_GAP = 5


class RecordShelf:
    def __init__(self, root: Path = ROOT, copies: Path = COPIES, cache: Path | None = raw_odds.CACHE) -> None:
        self.root, self._copies, self._cache = root, copies, cache
        self._index: dict[tuple[str, str], dict[str, list[Path]]] = {}

    def keys(self, day: str, dataspec: str = ALL_TICKETS) -> list[str]:
        """その開催日（YYYYMMDD）の、記録のある要求キー（0B30 ならレース）。"""
        return sorted(self._files_of(day, dataspec))

    def files(self, key: str, dataspec: str = ALL_TICKETS) -> list[RecordFile]:
        """その要求キーのファイル（取った順）。"""
        return sorted((RecordFile(path) for path in self._files_of(key[:8], dataspec).get(key, [])), key=lambda file: file.taken)

    def slips(self, race_id: str, dataspecs: Sequence[str] = (ALL_TICKETS,)) -> list[OddsSlip]:
        """そのレースの全部の断面（発表の古い順）。同じ種別・同じ発表分は1つにまとめる（中身はあとに届いたほう、取った時刻とファイルは最初）。"""
        found: dict[tuple[str, int, str], OddsSlip] = {}
        for dataspec in dataspecs:
            for file in self.files(race_id if dataspec == ALL_TICKETS else self.short(race_id), dataspec):
                for slip in filter(None, (self._slip(record, file) for record in file.records())):
                    first = found.get((slip.spec, slip.at, slip.kind))
                    found[slip.spec, slip.at, slip.kind] = replace(slip, taken=first.taken, path=first.path) if first else slip
        return sorted(found.values(), key=lambda slip: (slip.at, slip.spec))

    def seen(self, race_id: str, post: int, minutes: Sequence[int]) -> dict[int, OddsBoard]:
        """発走の K 分前に見えていた断面。決め方は raw_odds.choose と同じで、レコード種別ごとに見る（発表時刻が「発走 − K 分」以前で、いちばん新しい発売中の断面）。"""
        return self.pick(self.slips(race_id), post, minutes)

    @staticmethod
    def pick(slips: Sequence[OddsSlip], post: int, minutes: Sequence[int]) -> dict[int, OddsBoard]:
        """``slips`` は発表の古い順。"""
        chosen = {minute: {slip.spec: slip for slip in slips if slip.kind == raw_odds.MIDDLE and slip.at <= post - minute} for minute in minutes}
        return {minute: OddsBoard(found) for minute, found in chosen.items() if found}

    def confirmed(self, race_id: str) -> OddsBoard | None:
        """確定の断面。0B30 に無い券種は、時系列の確定から補う（単勝・複勝・枠連・馬連だけ）。どこにも無ければ None。"""
        found: dict[str, OddsSlip] = {}
        for dataspec in (ALL_TICKETS, *HISTORY):
            for slip in self.slips(race_id, (dataspec,)):
                if slip.kind in CONFIRMED:
                    found.setdefault(slip.spec, slip)
        return OddsBoard(found) if found else None

    @staticmethod
    def short(race_id: str) -> str:
        """時系列の要求キー（開催日・場・レース番号）。"""
        return race_id[:10] + race_id[14:16]

    @staticmethod
    def _slip(record: bytes, file: RecordFile) -> OddsSlip | None:
        at = raw_odds.minute(record)
        if at is None:
            return None
        slip = OddsSlip(record, at, file.taken, file.path)
        return replace(slip, at=at - DAY) if at > slip.taken_minute() + CLOCK_GAP else slip

    def _files_of(self, day: str, dataspec: str) -> dict[str, list[Path]]:
        """その日の要求キー → ファイル。置き場の一覧は、日ごとに1回だけ見る。"""
        if (day, dataspec) not in self._index:
            found: dict[str, list[Path]] = defaultdict(list)
            for path in (self.root / day).glob(f"{dataspec}-*.gz"):
                found[path.stem.split("-")[1]].append(path)
            for folder in (self._copies, self._cache / day[:4] if self._cache else None):
                for path in folder.glob(f"{dataspec}{day}*.rtd") if folder else ():
                    found[path.stem[len(dataspec):]].append(path)
            self._index[day, dataspec] = dict(found)
        return self._index[day, dataspec]
