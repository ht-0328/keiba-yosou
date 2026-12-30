"""ばんえいの予想（道具「ばんえいの予想」）の3連単の推奨買目を、4対象の通知（文と、表の画像の買い目の欄）に添える。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from 発走前の通知.banei_forecast_store import BaneiForecastStore
from 発走前の通知.banei_race_card import NO_PICKS, NOTES, STAKE
from 発走前の通知.banei_race_message import BaneiRaceMessage
from 発走前の通知.bet_footer import BetFooter
from 発走前の通知.venue_route import is_banei

#: 3連単の欄の名前（決めた方式の買い目と別の予想なので、どの予想のものかを書く）。
LABEL = "3連単の推奨買目（ばんえいの予想）"
#: 予想の記録が無い・読めないときに出す言葉。
MISSING = "予想を作れなかった"
#: 予想の記録を読めないときに受ける例外（書きかけの JSON・形の違う記録）。
_UNREADABLE = (OSError, ValueError, KeyError, TypeError)


class BaneiTrifecta:
    """4対象の通知のばんえいのレースに、ばんえいの予想の3連単（予想の組の確率が世間の見立てより高い組。オッズを見ずに決める）を添える。
    決めた方式（単勝・馬連・3連複）とは別の予想の買い目なので、欄を分けて名前を書く。決めた方式が見送りのレースにも出す。
    買う組が無ければ「なし」と理由、予想の記録が無いか読めなければ「予想を作れなかった」と出す（通知は止めない）。ばんえいでないレースには何も足さない。
    読むのは ``BaneiForecastStore`` の記録（そのレースの予想を作り直せなかったときは、前に作った同じレースの記録が残っていればそれを読む）。"""

    def __init__(self, store: BaneiForecastStore | None = None) -> None:
        self._store = store or BaneiForecastStore()

    def text(self, rid: str) -> list[str]:
        """通知の文の終わりに足す行（見出し・1着の馬ごとの行・説明）。"""
        if not is_banei(rid):
            return []
        picks = self._picks(rid)
        if picks is None:
            return [f"{LABEL}: {MISSING}"]
        if not picks:
            return [f"{LABEL}: なし（{NO_PICKS}）"]
        return [f"{LABEL}: {self._total(picks)}", *(f"- {line}" for line in BaneiRaceMessage.ticket_lines(picks)), *(f"- （{note}）" for note in NOTES)]

    def footer(self, rid: str, footer: BetFooter) -> BetFooter:
        """画像の買い目の欄に、3連単の行・点数と金額・説明を足す。"""
        if not is_banei(rid):
            return footer
        picks = self._picks(rid)
        if picks is None:
            return replace(footer, notes=(*footer.notes, f"{LABEL}: {MISSING}"))
        if not picks:
            return replace(footer, notes=(*footer.notes, f"{LABEL}: なし（{NO_PICKS}）"))
        total = f"{LABEL} {self._total(picks)}"
        return replace(footer, lines=(*footer.lines, *BaneiRaceMessage.ticket_lines(picks)), total=f"{footer.total} ＋ {total}" if footer.total else total,
                       notes=(*footer.notes, *(f"3連単: {note}" for note in NOTES)))

    def _picks(self, rid: str) -> list[dict[str, Any]] | None:
        """3連単の組（無ければ空）。予想の記録が無いか読めなければ None。"""
        try:
            forecast = self._store.load(rid)
            picks = None if forecast is None else list(forecast["picks"])
            if picks:
                BaneiRaceMessage.ticket_lines(picks)   # 形の違う記録を、ここで見つける
        except _UNREADABLE:
            return None
        return picks

    @staticmethod
    def _total(picks: list[dict[str, Any]]) -> str:
        return f"{len(picks)}点 {len(picks) * STAKE:,}円（1点 {STAKE}円）"
