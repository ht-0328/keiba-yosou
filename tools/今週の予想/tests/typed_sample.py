"""レースの型のテストで使う、架空の予想（保存した JSON と同じ形の辞書）を作る。"""

from __future__ import annotations

from typing import Any

RID = "2026120509050101"


def typed_forecast(corrected: dict[int, float], odds: dict[int, float], payout_rate: float | None = 0.5, top: int | None = None,
                   value: float | None = None, tickets: tuple[dict[str, Any], ...] = (), timing: str = "当日",
                   extras: dict[int, dict[str, Any]] | None = None, own: dict[int, tuple[float, float]] | None = None,
                   top3: dict[int, float] | None = None, level: str | None = None, klass: str = "1勝クラス",
                   styles: dict[int, str] | None = None) -> dict[str, Any]:
    """``corrected`` は 馬番 → 直した1着の確率、``odds`` は 馬番 → 単勝オッズ（人気はオッズの低い順に付ける）。
    型の印の ◎ は、直した1着の確率 × 単勝オッズ（期待値）のいちばん高い馬になる。``top``・``value`` は公開ルールの判定に残す直した ◎ とその期待値
    （型の印には使わない）。``own`` は 馬番 →（見立ての1着の確率, 見立ての3着以内の確率）。``top3`` は 馬番 → 予想の3着以内の確率
    （指定した馬だけ置き換える。ほかは 0.3 − 0.01 × 馬番）。``level`` は3連複の荒れ具合、``klass`` はクラス、``styles`` は 馬番 → 推定脚質。
    ``extras`` は 馬番 → その馬に足す項目。"""
    popularity = {number: place + 1 for place, number in enumerate(sorted(odds, key=lambda number: (odds[number], number)))}
    horses = []
    for number in corrected:
        horse = {"horse_no": number, "horse_name": f"馬{number}", "win_odds": odds[number], "popularity": popularity[number], "mark": "－",
                 "probability": (top3 or {}).get(number, 0.3 - 0.01 * number), "place_value": 0.9, "win_value": 0.9,
                 "style": (styles or {}).get(number)}
        if own is not None:
            horse.update({"own_win_probability": own[number][0], "own_probability": own[number][1]})
        horses.append({**horse, **(extras or {}).get(number, {})})
    judged = {"ready": top is not None, "top": top, "value": value, "probability": corrected.get(top) if top is not None else None,
              "odds": odds.get(top) if top is not None else None, "partners": [], "line": 1.25, "shobu": False,
              "reason": "" if top is not None else "単勝・複勝・馬連のオッズがそろわない",
              "corrected": {str(number): probability for number, probability in corrected.items()}}
    return {"rid": RID, "title": "テスト", "timing": timing, "header": {"競馬場": "阪神", "R": 1, "クラス": klass}, "payout_rate": payout_rate,
            "trio_upset": level, "horses": horses, "tickets": list(tickets), "public_rule": judged}


def stakes_tickets(trios: dict[tuple[int, ...], float], trifectas: dict[tuple[int, ...], float]) -> tuple[dict[str, Any], ...]:
    """重賞の買い目の候補（予想の JSON の買い目の形）。``trios``・``trifectas`` は 組（馬番の並び）→ 組の期待値。オッズは期待値 × 100。"""
    found = []
    for rule, ticket_type, joiner, combos in (("3連複（重賞）", "3連複", "-", trios), ("3連単（重賞）", "3連単", "→", trifectas)):
        for horses, value in combos.items():
            found.append({"rule": rule, "ticket_type": ticket_type, "combo": "".join(f"{number:02d}" for number in horses), "horses": list(horses),
                          "label": joiner.join(str(number) for number in horses), "stake_units": 0.5, "value": value, "probability": 0.01,
                          "odds": value * 100, "dropped": ""})
    return tuple(found)


def big_upset(forecast: dict[str, Any]) -> dict[str, Any]:
    """``forecast`` を、3連複が大荒れの見込みのレースにする（各馬に、単勝オッズから見た勝率 ``market_win`` も足す）。"""
    inverse = {int(horse["horse_no"]): 1 / float(horse["win_odds"]) for horse in forecast["horses"]}
    total = sum(inverse.values())
    horses = [{**horse, "market_win": inverse[int(horse["horse_no"])] / total} for horse in forecast["horses"]]
    return {**forecast, "horses": horses, "trio_upset": "大荒れ"}


#: 8頭の複勝の最低オッズ（1番が1番人気）。合計 3 にそろえた3着以内率は 1番 0.72 … 6番 0.25・7番 0.14・8番 0.10。
PLACE_ODDS = {1: 1.2, 2: 1.4, 3: 1.8, 4: 2.2, 5: 2.8, 6: 3.5, 7: 6.0, 8: 9.0}


def huge_upset(forecast: dict[str, Any], place_odds: dict[int, float] | None = None, probability: dict[int, float] | None = None) -> dict[str, Any]:
    """``forecast`` を、3連複が超荒れの見込みのレースにする（各馬に複勝の最低オッズ ``place_odds_low`` を足す。``probability`` は
    馬番 → 予想の3着以内の確率で、指定した馬だけ置き換える）。"""
    place_odds = place_odds or PLACE_ODDS
    horses = [{**horse, "place_odds_low": place_odds[int(horse["horse_no"])],
               **({"probability": (probability or {})[int(horse["horse_no"])]} if int(horse["horse_no"]) in (probability or {}) else {})}
              for horse in forecast["horses"]]
    return {**forecast, "horses": horses, "trio_upset": "超荒れ"}
