"""モデルの組ごとの判断の表: 判断がそろったレースと割れたレースを分けて、数と成績を出す。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from 共通 import codes
from 共通.render import Table

from .late_bets import BATTLE, SKIP, LateBets
from .late_note_data import LateNoteData
from .late_summary import LateSummary

HEADERS: tuple[str, ...] = ("区切り", "勝負のレース", "そろった", "そろったレースの回収率", "割れた", "割れたレースの回収率",
                            "見送りのレース", "うち勝負と見た組がある")
_ALL = "全体"


class NoteAgreementTable:
    """数えるのは、モデルの組ごとの判断の記録があるレース。勝負・見送りは、通知の買い目を決めた基準（今のモデルの平均）の型。
    「そろった」は、比べた組が全部、基準と同じ型で同じ軸だったレース。回収率は、勝負のレースの 6つの券種の合計（結果のあるレースだけ）。
    区切りは 全体・四半期・競馬場。そろったレースだけを買う形にするかは、買うレースが減ることも含めて、あとの期間で確かめてから決める。"""

    def table(self, data: LateNoteData) -> Table:
        rows = self._rows(data)
        backs = self._backs(data.settled)
        parts = [(_ALL, rows)]
        parts += [(str(quarter), part) for quarter, part in rows.groupby(pd.to_datetime(rows["day"]).dt.to_period("Q"))] if len(rows) else []
        parts += [(str(venue), part) for venue, part in rows.groupby("venue")]
        note = "回収率は 戻った額 ÷ 買った額（6つの券種の合計。結果のまだ無いレースは入れない）。レースが無い区切りは「—」。"
        return Table(list(HEADERS), [self._line(label, part, backs) for label, part in parts], title="モデルの組ごとの判断", note=note)

    def _line(self, label: str, rows: pd.DataFrame, backs: dict[str, tuple[float, float]]) -> list[Any]:
        battles, skips = rows[rows["kind"] == BATTLE], rows[rows["kind"] == SKIP]
        same, split = battles[battles["same"]], battles[~battles["same"]]
        return [label, len(battles), len(same), self._rate(same, backs), len(split), self._rate(split, backs),
                len(skips), int((skips["battles"] > 0).sum())]

    @staticmethod
    def _rate(rows: pd.DataFrame, backs: dict[str, tuple[float, float]]) -> str:
        settled = [backs[rid] for rid in rows["race_id"] if rid in backs]
        cost = sum(paid for paid, _ in settled)
        return f"{sum(back for _, back in settled) / cost:.1%}（{len(settled)}レース）" if cost else "—"

    @staticmethod
    def _backs(settled: pd.DataFrame) -> dict[str, tuple[float, float]]:
        """レースID → （買った額, 戻った額）。6つの券種の合計。"""
        if settled.empty:
            return {}
        cost, back = LateSummary.total(settled)
        totals = pd.DataFrame({"race_id": settled["race_id"].astype(str), "cost": cost, "back": back}).groupby("race_id").sum()
        return {str(rid): (float(row.cost), float(row.back)) for rid, row in totals.iterrows()}

    @classmethod
    def _rows(cls, data: LateNoteData) -> pd.DataFrame:
        """1レース1行: 開催日・競馬場・基準の型・そろったか・勝負と見た組の数。判断の記録のあるレースだけ。"""
        rows = [cls._row(rid, bets) for rid, bets in data.saved if bets.notes is not None and bets.notes.judgments]
        return pd.DataFrame(rows, columns=["race_id", "day", "venue", "kind", "same", "battles"]).astype({"same": bool})

    @staticmethod
    def _row(rid: str, bets: LateBets) -> dict[str, Any]:
        judged = bets.notes.judgments
        return {"race_id": rid, "day": f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}", "venue": codes.venue_name(rid[8:10]), "kind": bets.kind,
                "same": bool(judged["そろった"]), "battles": int(judged["勝負と見た組の数"])}
