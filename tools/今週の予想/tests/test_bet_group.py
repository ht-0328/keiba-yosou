"""BetGroup・BetRow（買い方1つぶんの買い目と、その中の1行）のテスト。馬番と金額は架空。"""

from __future__ import annotations

from 今週の予想.bet_group import BetGroup
from 今週の予想.bet_row import BetRow


def _group(rows: tuple[BetRow, ...], why: str = "◎ の期待値 1.31", name: str = "◎ の買い目") -> BetGroup:
    tickets = tuple((row.ticket_type, f"{index:02d}{point:02d}", row.yen) for index, row in enumerate(rows) for point in range(row.points))
    return BetGroup(name, tickets, rows, why)


def test_金額は_馬番1つの券種はそのまま_組で買う券種は各を付ける() -> None:
    assert BetRow("単勝", "5", 1, 1000).amount == "1,000円" and BetRow("複勝", "5", 1, 500).amount == "500円"
    assert BetRow("馬単", "1着流し 5 → 2・3", 2, 500).amount == "各 500円"
    assert BetRow("3連単", "5→2→3", 1, 100).amount == "各 100円"   # 組で買う券種は、1点でも「各」


def test_点数と金額は_精算に使う点から数える() -> None:
    group = _group((BetRow("単勝", "5", 1, 1000), BetRow("馬単", "1着流し 5 → 2・3", 2, 500)))
    assert (group.points, group.yen, group.total) == (3, 2000, "3点 2,000円")


def test_1文の書き方は_券種を区切りでつなぎ_最後に点数と金額と理由() -> None:
    group = _group((BetRow("単勝", "5", 1, 1000), BetRow("複勝", "5", 1, 1000), BetRow("馬単", "1着流し 5 → 2・3", 2, 500)))
    assert group.text() == "単勝 5 1,000円 ／ 複勝 5 1,000円 ／ 馬単 1着流し 5 → 2・3 各 500円（4点 3,000円。◎ の期待値 1.31）"


def test_同じ券種の形が2つ以上なら_1文の書き方は形ごとに点数を添える() -> None:
    group = _group((BetRow("3連複", "軸2頭流し 軸 2・10 − 相手 3・5", 2, 100), BetRow("3連複", "軸1頭流し 軸 3 − 相手 6・7・12", 3, 100)),
                   why="3連複は大荒れの見込み", name="大荒れの買い目")
    assert group.text() == ("3連複 軸2頭流し 軸 2・10 − 相手 3・5（2点） ／ 軸1頭流し 軸 3 − 相手 6・7・12（3点） 各 100円"
                            "（5点 500円。3連複は大荒れの見込み）")


def test_名前の下に添える理由は_名前から始まる理由の名前を繰り返さない() -> None:
    rows = (BetRow("3連複", "1-2-3", 1, 200),)
    assert _group(rows, why="重賞の買い目。組の期待値 1.10", name="重賞の買い目").note == "組の期待値 1.10"
    assert _group(rows).note == "◎ の期待値 1.31"
