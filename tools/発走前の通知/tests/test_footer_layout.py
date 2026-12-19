"""FooterLayout（表の画像の買い目の欄を、描く行の並びにする）のテスト。馬番と金額は架空。"""

from __future__ import annotations

from PIL import Image, ImageDraw

from 今週の予想.bet_group import BetGroup
from 今週の予想.bet_row import BetRow

from 発走前の通知 import image_style as style
from 発走前の通知.bet_footer import BetFooter
from 発走前の通知.footer_layout import FooterLayout

#: 買い目の欄の文の幅（px）。
WIDTH = 1178
STAR = BetGroup("☆ の買い目", (("単勝", "04", 300), ("複勝", "04", 500), ("3連複", "010406", 300), ("3連複", "010408", 300), ("3連複", "040608", 300)),
                (BetRow("単勝", "4", 1, 300), BetRow("複勝", "4", 1, 500), BetRow("3連複", "軸1頭流し 軸 4 − 相手 1・6・8", 3, 300)), "☆ の期待値 1.15")
UPSET = BetGroup("大荒れの買い目", tuple(("3連複", f"02{horse:02d}10", 100) for horse in (3, 5, 6, 7, 12)),
                 (BetRow("3連複", "軸2頭流し 軸 2・10 − 相手 3・5・6", 3, 100), BetRow("3連複", "軸1頭流し 軸 10 − 相手 7・12", 2, 100)),
                 "3連複は大荒れの見込み。◎ は見立て 6位なので、◎か○を含む印の組を広く（割安でない組は除く）" * 2)


def _layout() -> FooterLayout:
    return FooterLayout(ImageDraw.Draw(Image.new("RGB", (1, 1))), WIDTH)


def test_買い方ごとに_見出しの行と_券種と形ごとの行を並べ_最後に合計() -> None:
    lines = _layout().lines(BetFooter("買い目", groups=(STAR,)))
    assert [(line.head, line.text, line.points, line.amount) for line in lines] == [
        ("", "☆ の買い目", "5点", "1,700円"),
        ("単勝", "4", "1点", "300円"),
        ("複勝", "4", "1点", "500円"),
        ("3連複", "軸1頭流し 軸 4 − 相手 1・6・8", "3点", "各 300円"),
        ("", "合計", "5点", "1,700円"),
    ]
    assert lines[0].aside == "☆ の期待値 1.15"            # 短い理由は、買い方の名前の右に添える
    assert [line.rule for line in lines] == [False, False, False, False, True]   # 合計の前に線
    assert (lines[0].color, lines[-1].color) == (style.GOLD, style.GOLD)


def test_同じ券種が続く行は券種を繰り返さず_長い理由は見出しの次の行から折り返す() -> None:
    lines = _layout().lines(BetFooter("買い目", groups=(STAR, UPSET)))
    upset = next(index for index, line in enumerate(lines) if line.text == "大荒れの買い目")
    assert lines[upset].rule and lines[upset].aside == ""    # 2つめの買い方の前に線。長い理由は右に添えない
    reasons = [line for line in lines[upset + 1:] if line.color == style.DIM and not line.head and not line.indented]
    assert len(reasons) >= 2 and reasons[0].text.startswith("3連複は大荒れの見込み")
    rows = [line for line in lines[upset:] if line.indented]
    assert [(row.head, row.points) for row in rows] == [("3連複", "3点"), ("", "2点")]
    assert (lines[-1].text, lines[-1].points, lines[-1].amount) == ("合計", "10点", "2,200円")


def test_幅に収まらない形は_区切りで折り返し_2行目からは点数と金額を書かない() -> None:
    horses = "・".join(str(number) for number in range(1, 60))
    wide = BetGroup("超荒れの買い目", (("3連複", "010203", 100),), (BetRow("3連複", f"フォーメーション 7・8 − 3・5・10 − {horses}", 1, 100),), "穴 − ◎○▲")
    rows = [line for line in _layout().lines(BetFooter("買い目", groups=(wide,))) if line.indented]
    assert len(rows) >= 2 and (rows[0].head, rows[0].amount) == ("3連複", "各 100円")
    assert all((row.head, row.points, row.amount) == ("", "", "") for row in rows[1:])


def test_行だけの買い目は_1行ずつと合計_買い目が無ければ_なし_と理由() -> None:
    lines = _layout().lines(BetFooter("買い目", ("単勝 3◎ 100円", "馬単 3◎ → 7○（1点 100円）"), "合計 2点 200円（1点 100円）", ("理由",)))
    assert [line.text for line in lines] == ["単勝 3◎ 100円", "馬単 3◎ → 7○（1点 100円）", "合計 2点 200円（1点 100円）", "・理由"]
    assert not any(line.head or line.points or line.amount for line in lines)
    none = _layout().lines(BetFooter("買い目", notes=("型を判定できない",)))
    assert [line.text for line in none] == ["なし", "・型を判定できない"]
