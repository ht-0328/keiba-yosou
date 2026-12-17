"""目的ごとの候補の成績の表: 勝ち候補・穴の入着候補を、同じ条件の人気最上位と、同じレースで比べる。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from 共通.bootstrap_interval import BootstrapInterval
from 共通.render import Table

from .late_bets import LateBets
from .late_candidates import AXIS, HOLE, HOLE_BASE, WINNER, WINNER_BASE
from .late_note_data import LateNoteData
from .late_rule import FIELD_MIN, SHARE_LINE

HEADERS: tuple[str, ...] = ("範囲", "候補", "レース", "1着", "1着率", "3着以内", "3着以内率", "比べる馬との差", "差の95%の幅", "比べる馬と同じ馬")
#: 3着以内と見る着順。
_PLACES = 3
#: 候補 → （比べる馬の鍵, 比べる物差し）。物差しは 1（1着に来た率）か 3（3着以内に来た率）。
_PAIRS: dict[str, tuple[str, int]] = {WINNER: (WINNER_BASE, 1), HOLE: (HOLE_BASE, _PLACES)}
_NAMES: tuple[str, ...] = (WINNER, WINNER_BASE, HOLE, HOLE_BASE, AXIS)
_ALL, _UPSET = "全部のレース", f"荒れそうなレース（{FIELD_MIN}頭以上・1〜3番人気の支持 {SHARE_LINE:.0%} 未満）"


class NoteCandidateTable:
    """数えるのは、候補の記録と着順の両方があるレース。候補の馬に着順が付かなかった（取消・中止）レースは、来なかったと数える。
    比べる馬との差は、同じレースどうしで比べた、物差し（勝ち候補は 1着に来た率、穴の入着候補は 3着以内に来た率）の差（ポイント）。
    幅は、同じ開催日のレースをまとめて選び直して出す 95% の幅（``BootstrapInterval``）。0 をまたげば、差は偶然と区別できない。
    購入軸（今の ◎）は比べる馬を持たない（券種ごとの的中と回収で数える。``results.py``）。"""

    def __init__(self, interval: BootstrapInterval | None = None) -> None:
        self._interval = interval or BootstrapInterval(confidence=0.95)

    def table(self, data: LateNoteData) -> Table:
        rows = self._rows(data)
        body = [line for scope, part in ((_ALL, rows), (_UPSET, rows[rows["upset"]])) for line in self._scope(scope, part)]
        return Table(list(HEADERS), body, title="目的ごとの候補の成績", note="1着・3着以内は確定着順。差は 候補 − 比べる馬（ポイント）。")

    def _scope(self, scope: str, rows: pd.DataFrame) -> list[list[Any]]:
        lines = []
        for name, (base, places) in _PAIRS.items():
            both = rows[rows[name].notna() & rows[base].notna()]
            lines += [self._line(scope, name, both, name, self._gap(both, name, base, places), int((both[name] == both[base]).sum())),
                      self._line(scope, base, both, base)]
        return [*lines, self._line(scope, AXIS, rows[rows[AXIS].notna()], AXIS)]

    def _line(self, scope: str, label: str, rows: pd.DataFrame, column: str, gap: tuple[str, str] = ("—", "—"), same: int | str = "—") -> list[Any]:
        finish = rows[f"{column}_finish"]
        wins, places = int((finish == 1).sum()), int((finish <= _PLACES).sum())
        count = len(rows)
        return [scope, label, count, wins, self._rate(wins, count), places, self._rate(places, count), *gap, same]

    def _gap(self, rows: pd.DataFrame, name: str, base: str, places: int) -> tuple[str, str]:
        """（差, 差の 95% の幅）。ポイントで書く。レースが無ければ「—」。"""
        if rows.empty:
            return "—", "—"
        hit, base_hit = (rows[f"{name}_finish"] <= places).astype(float), (rows[f"{base}_finish"] <= places).astype(float)
        ones = pd.Series(1.0, index=rows.index)
        low, high = self._interval.difference(rows["day"], ones, base_hit, ones, hit)
        return f"{(hit.mean() - base_hit.mean()) * 100:+.1f}", f"{low * 100:+.1f}〜{high * 100:+.1f}"

    @staticmethod
    def _rate(hits: int, count: int) -> str:
        return f"{hits / count:.1%}" if count else "—"

    @classmethod
    def _rows(cls, data: LateNoteData) -> pd.DataFrame:
        """1レース1行: 開催日・荒れそうなレースか・候補ごとの馬番と着順（着順の付かなかった馬は欠損）。候補の記録と着順のあるレースだけ。"""
        finish_of = data.finish_of()
        rows = [cls._row(rid, bets, finish_of) for rid, bets in data.saved
                if rid in data.finished and bets.notes is not None and bets.notes.candidates]
        columns = ["race_id", "day", "upset", *_NAMES, *(f"{name}_finish" for name in _NAMES)]
        return pd.DataFrame(rows, columns=columns).astype({"upset": bool})

    @staticmethod
    def _row(rid: str, bets: LateBets, finish_of: dict[tuple[str, int], int]) -> dict[str, Any]:
        field = int((bets.notes.inputs or {}).get("頭数", 0))
        horses = {name: (bets.notes.candidates.get(name) or {}).get("馬番") for name in _NAMES}
        finishes = {f"{name}_finish": finish_of.get((rid, int(horse))) if horse is not None else None for name, horse in horses.items()}
        return {"race_id": rid, "day": rid[:8], "upset": field >= FIELD_MIN and bets.share is not None and bets.share < SHARE_LINE,
                **horses, **finishes}
