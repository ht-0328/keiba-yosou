"""RaceImage（中央と地方の通知に添付する表の画像）のテスト。予想の値は架空。描けて、行の数ぶんの高さになることを見る。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from 今週の予想.bet_group import BetGroup
from 今週の予想.bet_row import BetRow
from 今週の予想.forecast_columns import HORSE_NAME, HORSE_NO, MARK, PLACE_VALUE, PROBABILITY, WIN_ODDS, WIN_VALUE

from 地方の直前の買い目.late_bets import BATTLE, SKIP, LateBets
from 地方の直前の買い目.late_pick import LatePick

from 発走前の通知 import image_style as style
from 発走前の通知.jra_race_card import JraRaceCard
from 発走前の通知.local_expectation import LocalExpectation
from 発走前の通知.local_race_card import LocalRaceCard
from 発走前の通知.race_image import RaceImage


def _table() -> pd.DataFrame:
    return pd.DataFrame([
        {MARK: "◎", HORSE_NO: 6, HORSE_NAME: "イチバン", WIN_ODDS: 23.0, PROBABILITY: 0.18, PLACE_VALUE: 1.30, WIN_VALUE: 1.05},
        {MARK: "○", HORSE_NO: 10, HORSE_NAME: "ニバン", WIN_ODDS: 1.9, PROBABILITY: 0.80, PLACE_VALUE: 0.88, WIN_VALUE: 0.90},
        {MARK: "－", HORSE_NO: 3, HORSE_NAME: "とてもとてもとてもとてもながいなまえのうま", WIN_ODDS: 276.5, PROBABILITY: 0.01,
         PLACE_VALUE: 0.23, WIN_VALUE: 0.54},
    ])


#: 勝負のレースの買い目（単勝・馬単・3連単・ワイド・馬連・3連複の 6行と、合計の 1行）。
BETS = LateBets((LatePick(6, 23.0, 0.70, 1.10, (10, 3), (10,), (10,), (10,)),), kind=BATTLE)


def _card(late: LateBets | None, race_day: bool = True, expectation: LocalExpectation | None = None) -> LocalRaceCard:
    return LocalRaceCard(heading="園田 5R", name="テスト特別", post="12:40 発走", timing="当日の時点", race_day=race_day,
                         table=_table(), frames={6: 5, 10: 7}, late=late, expectation=expectation or LocalExpectation(0.21, "A"))


def _height(footer_lines: int) -> int:
    return style.PAD * 2 + style.HEADER_H + style.COLUMN_H + style.ROW_H * 3 + 22 + style.FOOTER_LINE_H * footer_lines


def test_見出し_列の見出し_行_買い目の行と合計のぶんの高さで描く(tmp_path: Path) -> None:
    image = RaceImage().draw(_card(BETS))
    assert image.size == (style.WIDTH, _height(6 + 1))
    image.save(tmp_path / "表.png")
    assert (tmp_path / "表.png").stat().st_size > 0


def test_長い理由は折り返す() -> None:
    reason = "9頭（11頭以上で買う）・1〜3番人気の支持 75.2%（70% 未満で買う）・買う馬らしさ 0.40（0.55 以上で買う）・戻りの見込み 0.90（1.00 以上で買う）" * 2
    assert RaceImage().draw(_card(LateBets((), reason, kind=SKIP))).height > _height(1 + 1)   # 「なし」と、何行かに分かれた理由


def test_期待度の札は見出しの発走時刻の左に描き_無ければ描かない() -> None:
    bets = BETS
    with_badge = RaceImage().draw(_card(bets, expectation=LocalExpectation(0.50, "S")))
    without = RaceImage().draw(_card(bets, expectation=LocalExpectation(None, None)))
    assert with_badge.size == without.size
    # 札は上の段（見出しの帯の中、発走時刻の左）。その帯の中の色が変わり、下の表は同じ
    header = (style.PAD, style.PAD, style.WIDTH - style.PAD, style.PAD + style.HEADER_H)
    assert with_badge.crop(header).tobytes() != without.crop(header).tobytes()
    below = (0, style.PAD + style.HEADER_H, style.WIDTH, with_badge.height)
    assert with_badge.crop(below).tobytes() == without.crop(below).tobytes()
    assert _card(bets).badge == "期待度 A" and _card(bets, expectation=LocalExpectation(None, None)).badge == ""


def test_列の幅は画像の幅に収まる() -> None:
    from 発走前の通知.race_image import COLUMNS
    assert sum(width for _, _, width, _ in COLUMNS) == style.WIDTH - style.PAD * 2


def test_馬名の右に推定脚質を脚質の色で描き_無い馬は横線() -> None:
    from 発走前の通知.race_image import COLUMNS
    card = LocalRaceCard(heading="園田 5R", name="", post="", timing="当日の時点", race_day=True, table=_table(), frames={},
                         styles={6: "逃げ", 10: "追込"})
    image = RaceImage().draw(card).convert("RGB")
    left = style.PAD + sum(width for key, _, width, _ in COLUMNS[:[key for key, *_ in COLUMNS].index("style")])
    width = next(width for key, _, width, _ in COLUMNS if key == "style")

    def colors(row: int) -> set:
        top = style.PAD + style.HEADER_H + style.COLUMN_H + style.ROW_H * row
        return {image.getpixel((x, y)) for x in range(left, left + width) for y in range(top + 4, top + style.ROW_H - 4)}

    assert style.STYLE_COLORS["逃げ"] in colors(0)
    assert style.STYLE_COLORS["追込"] in colors(1)
    assert not set(style.STYLE_COLORS.values()) & colors(2)   # 3番は脚質が無いので「-」（色を付けない）


def test_馬番の左に枠番を枠の色の札で描き_枠番の無い馬は横線() -> None:
    from 発走前の通知.race_image import COLUMNS
    image = RaceImage().draw(_card(None)).convert("RGB")
    keys = [key for key, *_ in COLUMNS]
    left = style.PAD + sum(width for _, _, width, _ in COLUMNS[:keys.index("frame")])
    width = COLUMNS[keys.index("frame")][2]

    def colors(row: int) -> set:
        top = style.PAD + style.HEADER_H + style.COLUMN_H + style.ROW_H * row
        return {image.getpixel((x, y)) for x in range(left, left + width) for y in range(top + 4, top + style.ROW_H - 4)}

    assert style.FRAME_COLORS[5] in colors(0)   # 6番は5枠（黄）
    assert style.FRAME_COLORS[7] in colors(1)   # 10番は7枠（橙）
    assert not set(style.FRAME_COLORS.values()) & colors(2)   # 3番は枠番が無いので「-」


def test_買い目が無いときは_なし_と理由の行のぶん() -> None:
    assert RaceImage().draw(_card(None, race_day=False)).height == _height(2)   # 「なし」と、前日の時点の理由
    assert RaceImage().draw(_card(None)).height == _height(1)
    assert RaceImage().draw(_card(LateBets.none("時系列オッズの断面がまだ無い"))).height == _height(2)
    assert RaceImage().draw(_card(LateBets((), "10頭（11頭以上で買う）", kind=SKIP))).height == _height(2)   # 見送りの理由


def test_枠番の無い馬や無印でも描ける() -> None:
    card = LocalRaceCard(heading="2026110550080305（2026-11-05）の予測: 当日の時点", name="", post="", timing="当日の時点",
                         race_day=True, table=_table(), frames={})
    assert RaceImage().draw(card).width == style.WIDTH


#: 中央の ◎ の買い目（単勝・複勝・馬単の 3行）と、☆ の買い目（単勝・複勝の 2行）。
TOP_GROUP = BetGroup("◎ の買い目", (("単勝", "06", 1000), ("複勝", "06", 1000), ("馬単", "0603", 500), ("馬単", "0610", 500)),
                     (BetRow("単勝", "6", 1, 1000), BetRow("複勝", "6", 1, 1000), BetRow("馬単", "1着流し 6 → 3・10", 2, 500)),
                     "◎ の期待値 1.31")
STAR_GROUP = BetGroup("☆ の買い目", (("単勝", "06", 300), ("複勝", "06", 500)),
                      (BetRow("単勝", "6", 1, 300), BetRow("複勝", "6", 1, 500)), "☆ の期待値 1.12")


def _jra_card(groups: tuple[BetGroup, ...] = (), bet_reason: str = "") -> JraRaceCard:
    table = pd.concat([_table(), pd.DataFrame([
        {MARK: "消", HORSE_NO: 8, HORSE_NAME: "キケン", WIN_ODDS: 2.4, PROBABILITY: 0.35, PLACE_VALUE: 0.80, WIN_VALUE: 0.70},
        {MARK: "－", HORSE_NO: float("nan"), HORSE_NAME: "バンゴウナシ", WIN_ODDS: float("nan"), PROBABILITY: 0.02,
         PLACE_VALUE: float("nan"), WIN_VALUE: None},
    ])], ignore_index=True)
    return JraRaceCard(heading="京都 11R", name="みやこＳ", post="15:35 発走", timing="当日の時点", race_day=True,
                       type_text="型: 期待値狙い（1・2番人気の3着以内の確率の合計 0.57・3連複は中荒れの見込み）", table=table,
                       frames={6: 5, 8: 6}, bet_groups=groups, bet_yen=sum(group.yen for group in groups), bet_reason=bet_reason,
                       type_badge="期待値狙い")


def test_中央は消の札と_値の無い馬も描き_買い方の見出しと_券種ごとの行と_合計のぶんの高さ() -> None:
    card = _jra_card((TOP_GROUP,))
    assert (card.footer.label, card.badge) == ("買い目", "期待値狙い")
    assert card.bet_lines == ["買い目（合計 3,000円）", "**◎ の買い目**（4点 3,000円。◎ の期待値 1.31）", "・単勝 6 1,000円", "・複勝 6 1,000円",
                              "・馬単 1着流し 6 → 3・10 各 500円（2点）"]
    image = RaceImage().draw(card)
    assert image.size == (style.WIDTH, _height(1 + 3 + 1) + style.ROW_H * 2)   # 買い方の見出し・券種の 3行・合計


def test_中央で買い方が2つあるときは_買い方ごとに見出しと行を並べる() -> None:
    card = _jra_card((TOP_GROUP, STAR_GROUP))
    assert card.bet_lines[0] == "買い目（合計 3,800円）" and card.bet_lines[-3:] == ["**☆ の買い目**（2点 800円。☆ の期待値 1.12）", "・単勝 6 300円",
                                                                           "・複勝 6 500円"]
    assert RaceImage().draw(card).height == _height((1 + 3) + (1 + 2) + 1) + style.ROW_H * 2


def test_中央で買わないときは_なし_と理由() -> None:
    card = _jra_card(bet_reason="◎ 6 の期待値 1.10。1.20 以上で ◎ の買い目を買う")
    assert card.bet_lines == ["買い目: なし（◎ 6 の期待値 1.10。1.20 以上で ◎ の買い目を買う）"]
    assert RaceImage().draw(card).height == _height(2) + style.ROW_H * 2


def test_中央の買い目の欄は_買い方ごとの買い目で_買い目に添える1行は小さく添える() -> None:
    plain = _jra_card((STAR_GROUP,))
    assert plain.footer.groups == (STAR_GROUP,) and plain.footer.lines == () and not plain.footer.none
    assert plain.footer.notes == ()
    # 見送った買い目と理由などの1行は、買い目の行にせず小さく添える（買い目は変わらない）
    noted = replace(plain, bet_note="※ ◎ の買い目は見送り（逃げ・先行が少なく、差し・追込の ◎ が届きにくい）")
    assert noted.footer.groups == plain.footer.groups
    assert noted.footer.notes == ("※ ◎ の買い目は見送り（逃げ・先行が少なく、差し・追込の ◎ が届きにくい）",)
    assert RaceImage().draw(noted).height > RaceImage().draw(plain).height
    # 買わないレースは「なし」と理由だけ
    none = _jra_card(bet_reason="型を判定できない")
    assert none.footer.none and none.footer.groups == ()
    assert none.footer.notes == ("型を判定できない",)
