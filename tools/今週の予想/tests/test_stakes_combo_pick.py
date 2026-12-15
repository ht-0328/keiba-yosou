"""StakesComboPick（平地の重賞の買い目を、候補から選ぶ）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.stakes_combo_pick import DANGER_DROPPED, NO_CANDIDATES, ONLY_DANGERS, StakesComboPick
from 今週の予想.tests.typed_sample import stakes_tickets

#: 3連複の候補 7点（期待値の高い順に 1-2-3 … 3-4-5）と、3連単の候補 12点（1着 1・2着 2〜4・3着 5〜8）。
TRIOS = {(1, 2, 3): 1.70, (1, 2, 4): 1.60, (1, 3, 4): 1.50, (2, 3, 4): 1.40, (1, 2, 5): 1.30, (1, 3, 5): 1.20, (3, 4, 5): 1.10}
TRIFECTAS = {(1, second, third): 2.5 - 0.05 * (4 * second + third) for second in (2, 3, 4) for third in (5, 6, 7, 8)}


def _forecast(klass: str = "G2", tickets: tuple[dict, ...] | None = None) -> dict:
    return {"header": {"クラス": klass}, "tickets": list(stakes_tickets(TRIOS, TRIFECTAS) if tickets is None else tickets)}


def test_重賞の買い目は_3連複を5点と3連単を10点_期待値の高い順に選ぶ() -> None:
    pick = StakesComboPick.of(_forecast())
    assert pick.graded and pick.reason == ""
    assert [ticket["combo"] for ticket in pick.of_type("3連複")] == ["010203", "010204", "010304", "020304", "010205"]
    trifectas = pick.of_type("3連単")
    assert len(trifectas) == 10 and [ticket["value"] for ticket in trifectas] == sorted((ticket["value"] for ticket in trifectas), reverse=True)
    assert trifectas[0]["combo"] == "010205" and "010407" not in [ticket["combo"] for ticket in trifectas]          # 期待値の低い2点は入らない
    assert pick.tickets == (*pick.of_type("3連複"), *trifectas)          # 3連複・3連単の順


def test_消の馬を含む組は買わず_その分は次に期待値の高い組で埋める() -> None:
    pick = StakesComboPick.of(_forecast(), dangers=(2,))
    assert [ticket["combo"] for ticket in pick.of_type("3連複")] == ["010304", "010305", "030405"]          # 2 を含む4点を除くと3点しか残らない
    assert all(2 not in ticket["horses"] for ticket in pick.tickets) and len(pick.of_type("3連単")) == 8
    filled = StakesComboPick.of(_forecast(), dangers=(5,))
    assert [ticket["combo"] for ticket in filled.of_type("3連複")] == ["010203", "010204", "010304", "020304"]
    assert len(filled.of_type("3連単")) == 9          # 3着 5 の3点を除いた9点


def test_外した組と_期待値が線に届かない組は買わない() -> None:
    tickets = stakes_tickets({(1, 2, 3): 1.20, (1, 2, 4): 0.99}, {(1, 2, 3): 1.00})
    tickets[0]["dropped"] = "オッズ無し"
    pick = StakesComboPick.of(_forecast(tickets=tickets))
    assert [(ticket["ticket_type"], ticket["combo"]) for ticket in pick.tickets] == [("3連単", "010203")]


def test_重賞でなければ選ばず_重賞で買う組が無ければ理由を出す() -> None:
    other = StakesComboPick.of(_forecast("オープン"))
    assert not other.graded and other.tickets == () and other.reason == ""
    empty = StakesComboPick.of(_forecast(tickets=()))
    assert empty.graded and empty.tickets == () and empty.reason == NO_CANDIDATES
    doubted = StakesComboPick.of(_forecast(tickets=stakes_tickets({(1, 2, 3): 1.3}, {(2, 1, 3): 1.2})), dangers=(1,))
    assert doubted.tickets == () and doubted.reason == ONLY_DANGERS

def test_予想に残すのは_選んだ組と_消の馬を含むので飛ばした組だけで_残した予想から読み直しても同じ組を選ぶ() -> None:
    other = {"rule": "単勝", "ticket_type": "単勝", "combo": "01", "horses": [1], "label": "1", "value": 1.3, "odds": 3.0, "dropped": ""}
    forecast = _forecast()
    forecast["tickets"] = [other, *forecast["tickets"]]
    pick = StakesComboPick.of(forecast, dangers=(5,))
    # 3連複は 1-2-5（5 を含む）を飛ばして 1-2-3・1-2-4・1-3-4・2-3-4 と、その次の 3-4-5 も 5 を含むので 4点。1-3-5 も飛ばす
    assert [ticket["combo"] for ticket in pick.passed if ticket["ticket_type"] == "3連複"] == ["010205", "010305", "030405"]
    kept = pick.kept(forecast["tickets"])
    assert kept[0] is other          # ほかの買い方の買い目はそのまま
    trios = [ticket for ticket in kept if ticket["rule"] == "3連複（重賞）"]
    assert [(ticket["combo"], ticket["dropped"]) for ticket in trios] == [
        ("010203", ""), ("010204", ""), ("010304", ""), ("020304", ""), ("010205", DANGER_DROPPED), ("010305", DANGER_DROPPED), ("030405", DANGER_DROPPED)]
    trifectas = [ticket for ticket in kept if ticket["rule"] == "3連単（重賞）"]
    assert sum(1 for ticket in trifectas if not ticket["dropped"]) == 9 and sum(1 for ticket in trifectas if ticket["dropped"] == DANGER_DROPPED) == 3
    assert forecast["tickets"][5]["dropped"] == ""          # もとの買い目は書き換えない
    # 残した予想から読み直す（消 は同じ）: 同じ組を選ぶ
    again = StakesComboPick.of({**forecast, "tickets": kept}, dangers=(5,))
    assert again.tickets == pick.tickets and again.passed == ()
    # 点数より多い候補は残さない（3連単の 12点のうち、買う10点だけ）
    plain = StakesComboPick.of(_forecast())
    assert len(plain.kept(_forecast()["tickets"])) == 5 + 10 and plain.passed == ()
    # 全部が 消 の馬を含む重賞は、残した予想から読み直しても、同じ理由を出す
    only = _forecast(tickets=stakes_tickets({(1, 2, 3): 1.3}, {(2, 1, 3): 1.2}))
    doubted = StakesComboPick.of(only, dangers=(1,))
    assert StakesComboPick.of({**only, "tickets": doubted.kept(only["tickets"])}, dangers=(1,)).reason == ONLY_DANGERS
