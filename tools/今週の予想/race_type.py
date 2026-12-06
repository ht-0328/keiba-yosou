"""レースの型: 自信あり（的中狙い）・荒れる（高配当狙い）・混戦（期待値狙い）のどれかを、直した1着の確率と荒れ具合の予測から決める。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.corrected_win import corrected_shares

#: 型の名前。
CONFIDENT, UPSET, OPEN = "自信あり", "荒れる", "混戦"
#: 型 → 狙い（買い方の方針）。
AIMS: dict[str, str] = {CONFIDENT: "的中狙い", UPSET: "高配当狙い", OPEN: "期待値狙い"}
#: 買い目の出ないレースで、狙いの代わりに出す字。
SKIP = "見送り"
#: 型を並べる順（その日の成績の行の順）。
KINDS: tuple[str, ...] = (CONFIDENT, UPSET, OPEN)
#: 自信ありにする線: 勝つ確率1位の馬の確率（レースの中で合計 1 にそろえた値）と、2番手との差。
CONFIDENT_TOP_LINE = 0.35
CONFIDENT_GAP_LINE = 0.10
#: 荒れるにする線: 配当率（荒れ具合の予測の、券種ごとの「中荒れ以上の確率」の平均。予想の JSON の ``payout_rate``）。
#: 過去の確かめでは、年ごとに学び直した予測の 0.65 以上（全レースの上から約4割）を荒れる側にした。通知が出す配当率はそれより高めに出るので
#: （通知の記録では 0.65 以上が6割近い）、通知の記録で同じ割合（上から約4割）になる値を線にする。
UPSET_RATE_LINE = 0.77
#: 予想の JSON の、配当率の鍵。
_PAYOUT_RATE = "payout_rate"


@dataclass(frozen=True)
class RaceType:
    """1レースの型。先に当てはまったものに決める（1レースは1つの型だけ）。

    - 自信あり: 勝つ確率1位の馬の確率が ``CONFIDENT_TOP_LINE`` 以上で、2番手との差が ``CONFIDENT_GAP_LINE`` 以上。
    - 荒れる: 自信ありでなく、配当率が ``UPSET_RATE_LINE`` 以上。
    - 混戦: どちらでもない（配当率が無いレースも混戦にする）。
    勝つ確率は、公開ルールの判定が残した全頭の直した1着の確率（``public_rule`` の ``corrected``）。無ければ判定できない（``kind`` が None）。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 確率1位が 0.42・2番手が 0.20 なら自信あり。確率1位が 0.28 で配当率が 0.80 なら荒れる。確率1位が 0.28 で配当率が 0.55 なら混戦。
    """

    kind: str | None
    top_share: float | None
    gap: float | None
    payout_rate: float | None
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any]) -> RaceType:
        shares = sorted(corrected_shares(forecast).values(), reverse=True)
        rate = forecast.get(_PAYOUT_RATE)
        rate = float(rate) if isinstance(rate, (int, float)) else None
        if len(shares) < 2:
            return cls(None, None, None, rate, _missing_reason(forecast))
        top, gap = shares[0], shares[0] - shares[1]
        if top >= CONFIDENT_TOP_LINE and gap >= CONFIDENT_GAP_LINE:
            return cls(CONFIDENT, top, gap, rate)
        if rate is not None and rate >= UPSET_RATE_LINE:
            return cls(UPSET, top, gap, rate)
        return cls(OPEN, top, gap, rate)

    @property
    def judged(self) -> bool:
        return self.kind is not None

    @property
    def aim(self) -> str:
        """狙い（例 ``的中狙い``）。判定できなければ空。"""
        return AIMS.get(self.kind or "", "")

    def text(self, bought: bool = True, doing: str = "") -> str:
        """通知の1行。買い目の出るレースは狙い（例 ``型: 混戦 → 期待値狙い（勝つ確率1位 28%・2番手との差 6ポイント・荒れる見込み 55%）``）、
        出ないレース（``bought`` が偽）は狙いの代わりに見送り（例 ``型: 混戦 → 見送り（…）``）。言うことと買うものを食い違わせないため。
        ``doing`` を渡すと、狙いの代わりにそれを出す（例 型の買い目は無く大荒れの買い目だけを買うレースの ``大荒れ狙い``）。
        かっこの中は、型を決めるのに使った数だけ（自信ありは荒れる見込みを使わずに決まるので、出さない）。"""
        if not self.judged:
            return f"型: 判定できない（{self.reason}）"
        rate = f"・荒れる見込み {self.payout_rate:.0%}" if self.payout_rate is not None and self.kind != CONFIDENT else ""
        doing = doing or (self.aim if bought else SKIP)
        return f"型: {self.kind} → {doing}（勝つ確率1位 {self.top_share:.0%}・2番手との差 {self.gap * 100:.0f}ポイント{rate}）"


def _missing_reason(forecast: dict[str, Any]) -> str:
    """直した1着の確率が無い理由。"""
    if forecast.get("timing") != "当日":
        return "当日の予想で判定する"
    judged = forecast.get("public_rule") or {}
    return str(judged.get("reason") or "直した1着の確率が予想に入っていない（前の版の予想）")
