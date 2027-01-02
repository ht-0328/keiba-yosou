"""仮想運用の記録と、同じレースの通知の買い目を、確定の払戻で精算する。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from 帯狙い.virtual_rules import OBI_YEN, UNIT_YEN
from 帯狙い.virtual_win_report import WIN_PICKS

#: 単勝の払戻を引くときの券種の名前と、組番の桁数（馬番2桁）。
_WIN, _DIGITS = "単勝", 2
#: 通知の記録の既定の置き場所（中央）と、投稿に成功した記録の印。
DEFAULT_NOTICES = Path(__file__).resolve().parents[2] / "reports" / "発走前の通知" / "通知の記録" / "中央"
_POSTED = "成功"


class VirtualSettler:
    """``trifecta`` はその日の3連単の払戻（列 ``race_id``・``combo``・``yen``。100円あたり）、``payouts`` は全券種の払戻を引く部品
    （``その日の結果.day_payouts.DayPayouts`` と同じ ``yen(race_id, 券種, 組番)``）。``notices`` は通知の記録の置き場所。

    ``settle`` は1つの記録の精算を返す。そのレースの払戻がまだ届いていなければ None。
    帯 = そのレースで的中した券の払戻の合計が 100万円以上。返還（取消の馬を含む組）は払戻に数えない。
    """

    def __init__(self, trifecta: pd.DataFrame, payouts: Any, notices: Path = DEFAULT_NOTICES) -> None:
        self._yen = trifecta.groupby(["race_id", "combo"])["yen"].sum().to_dict() if len(trifecta) else {}
        self._races = set(trifecta["race_id"].astype(str)) if len(trifecta) else set()
        self._payouts = payouts
        self._notices = notices

    def settle(self, record: dict[str, Any], now: datetime) -> dict[str, Any] | None:
        race_id = record["rid"]
        if race_id not in self._races:
            return None
        winners = [{"組": combo, "払戻": int(yen)} for (race, combo), yen in self._yen.items() if race == race_id]
        return {
            "rid": race_id, "開催日": record["開催日"], "精算した時刻": now.isoformat(timespec="seconds"), "3連単の当たり": winners,
            "買い方": {name: self._bet(race_id, bet) for name, bet in record.get("買い方", {}).items()},
            "通知の買い目": self._notice(race_id, record["開催日"]),
            WIN_PICKS: self._win(race_id, record.get(WIN_PICKS)),
        }

    def _win(self, race_id: str, picks: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]] | None:
        """単勝の見立ての精算（100円ずつ）。見立ての無い記録は None。"""
        if not picks:
            return None
        return {name: {"◎": self._win_bet(race_id, pick["◎"], pick["◎のオッズ"]),
                       "期待値の馬": [self._win_bet(race_id, horse["馬番"], horse["オッズ"]) for horse in pick["期待値の馬"]]}
                for name, pick in picks.items()}

    def _win_bet(self, race_id: str, horse_no: int, odds: float) -> dict[str, Any]:
        yen = self._payouts.yen(race_id, _WIN, f"{horse_no:0{_DIGITS}d}")
        return {"馬番": horse_no, "買ったときのオッズ": odds, "払戻": int(yen or 0)}

    def _bet(self, race_id: str, bet: dict[str, Any]) -> dict[str, Any]:
        hits = [{"組": ticket["組"], "金額": ticket["金額"], "買ったときのオッズ": ticket["オッズ"],
                 "払戻": int(self._yen[(race_id, ticket["組"])] * ticket["金額"] // UNIT_YEN)}
                for ticket in bet["買い目"] if (race_id, ticket["組"]) in self._yen]
        return self._result(int(bet["金額"]), hits)

    def _notice(self, race_id: str, day: str) -> dict[str, Any] | None:
        """同じレースで通知した買い目（投稿に成功した最後の記録）の精算。通知の記録が無ければ None。"""
        notice = self._latest_notice(race_id, day)
        if notice is None:
            return None
        hits, cost, unknown = [], 0, 0
        for ticket in notice["判断"].get("買い目", []):
            cost += int(ticket["金額"])
            yen = self._payouts.yen(race_id, ticket["券種"], ticket["組番"])
            unknown += yen is None
            if yen:
                hits.append({"券種": ticket["券種"], "組": ticket["組番"], "金額": ticket["金額"], "払戻": int(yen * ticket["金額"] // UNIT_YEN)})
        return {**self._result(cost, hits), "型": notice["判断"].get("型"), "精算できなかった点数": int(unknown)}

    def _latest_notice(self, race_id: str, day: str) -> dict[str, Any] | None:
        posted = [notice for notice in (json.loads(path.read_text(encoding="utf-8")) for path in sorted((self._notices / day).glob(f"{race_id}-*.json")))
                  if notice.get("投稿", {}).get("結果") == _POSTED]
        return posted[-1] if posted else None

    @staticmethod
    def _result(cost: int, hits: list[dict[str, Any]]) -> dict[str, Any]:
        back = sum(hit["払戻"] for hit in hits)
        top = max(hits, key=lambda hit: hit["払戻"], default=None)
        single = top is not None and top["金額"] == UNIT_YEN and top["払戻"] >= OBI_YEN
        return {"投資": cost, "払戻": back, "帯": back >= OBI_YEN, "帯の種類": ("100円の帯" if single else "複数口の帯") if back >= OBI_YEN else "",
                "当たった買い目": hits}
