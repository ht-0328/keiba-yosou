"""RaceImage（中央と地方の通知に添付する表の画像）のテスト。予想の値は架空。描けて、行の数ぶんの高さになることを見る。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from 今週の予想.forecast_columns import HORSE_NAME, HORSE_NO, MARK, PLACE_VALUE, PROBABILITY, WIN_ODDS, WIN_VALUE

from 地方の推奨買目.mark_bets import MarkBets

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


HEADING = "買う（見込みの回収率 112%）。合計 5,000円"


def _card(marks: MarkBets, race_day: bool = True, expectation: LocalExpectation | None = None) -> LocalRaceCard:
    return LocalRaceCard(heading="園田 5R", name="テスト特別", post="12:40 発走", timing="当日の時点", race_day=race_day,
                         table=_table(), frames={6: 5, 10: 7}, marks=marks, expectation=expectation or LocalExpectation(0.21, "A"))


def _height(footer_lines: int) -> int:
    return style.PAD * 2 + style.HEADER_H + style.COLUMN_H + style.ROW_H * 3 + 22 + style.FOOTER_LINE_H * footer_lines


def test_見出し_列の見出し_行_印の買い目の行と見出しのぶんの高さで描く(tmp_path: Path) -> None:
    marks = MarkBets(HEADING, ("単勝（1点 計 2,000円）: 6 2,000円", "馬単（1点 計 1,500円）: 6→10 1,500円", "3連単（1点 計 1,500円）: 6→10→3 1,500円"))
    image = RaceImage().draw(_card(marks))
    assert image.size == (style.WIDTH, _height(3 + 1))
    image.save(tmp_path / "表.png")
    assert (tmp_path / "表.png").stat().st_size > 0


def test_長い券種の行は折り返す() -> None:
    line = "3連単（27点 計 2,700円）: " + "・".join(f"{a}→{b}→{c} 100円" for a in (1, 2, 3) for b in (4, 5, 6) for c in (7, 8, 9))
    image = RaceImage().draw(_card(MarkBets(HEADING, (line,))))
    assert image.height > _height(1 + 1)   # 27点は1行に収まらないので、3連単の行が何行かに分かれる
    note = "☆ 4 は複勝の期待値 0.61 で線の 1.25 に届かないので、買い目の相手に入れていない（買い方の名前からも ☆ を除いた）" * 2
    assert RaceImage().draw(_card(MarkBets(HEADING, (note,)))).height > _height(1 + 1)   # 区切りの無い長い行は字で折り返す


def test_期待度の札は見出しの発走時刻の左に描き_無ければ描かない() -> None:
    bets = MarkBets(HEADING, ("単勝（1点 計 2,000円）: 6 2,000円",))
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
    image = RaceImage().draw(_card(MarkBets())).convert("RGB")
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
    assert RaceImage().draw(_card(MarkBets(), race_day=False)).height == _height(2)   # 「なし」と、前日の時点の理由
    assert RaceImage().draw(_card(MarkBets())).height == _height(1)
    assert RaceImage().draw(_card(MarkBets.none("印の買い目を出せない: オッズがまだ無い"))).height == _height(2)


def test_枠番の無い馬や無印でも描ける() -> None:
    card = LocalRaceCard(heading="2026110550080305（2026-11-05）の予測: 当日の時点", name="", post="", timing="当日の時点",
                         race_day=True, table=_table(), frames={})
    assert RaceImage().draw(card).width == style.WIDTH


def _jra_card(bet: str = "", bet_yen: int = 0, bet_reason: str = "") -> JraRaceCard:
    table = pd.concat([_table(), pd.DataFrame([
        {MARK: "消", HORSE_NO: 8, HORSE_NAME: "キケン", WIN_ODDS: 2.4, PROBABILITY: 0.35, PLACE_VALUE: 0.80, WIN_VALUE: 0.70},
        {MARK: "－", HORSE_NO: float("nan"), HORSE_NAME: "バンゴウナシ", WIN_ODDS: float("nan"), PROBABILITY: 0.02,
         PLACE_VALUE: float("nan"), WIN_VALUE: None},
    ])], ignore_index=True)
    return JraRaceCard(heading="京都 11R", name="みやこＳ", post="15:35 発走", timing="当日の時点", race_day=True,
                       type_text="型: 混戦 → 期待値狙い（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）", table=table,
                       frames={6: 5, 8: 6}, bet=bet, bet_yen=bet_yen, bet_reason=bet_reason, type_badge="期待値狙い")


def test_中央は消の札と_値の無い馬も描き_型ごとの買い目の行と合計のぶんの高さ() -> None:
    card = _jra_card("単勝 6 100円 ／ 馬単 1着流し 6 → 3・8・10 各 100円（4点 400円。◎ の期待値 1.31）", 400)
    assert (card.footer.label, card.footer.total, card.badge) == ("買い目", "合計 400円", "期待値狙い")
    assert card.bet_line == "買い目（合計 400円）: 単勝 6 100円 ／ 馬単 1着流し 6 → 3・8・10 各 100円（4点 400円。◎ の期待値 1.31）"
    image = RaceImage().draw(card)
    assert image.size == (style.WIDTH, _height(1 + 1) + style.ROW_H * 2)


def test_中央で買わないときは_なし_と理由() -> None:
    card = _jra_card(bet_reason="◎ の期待値 1.10。1.20 以上で買う")
    assert card.bet_line == "買い目: なし（◎ の期待値 1.10。1.20 以上で買う）"
    assert RaceImage().draw(card).height == _height(2) + style.ROW_H * 2


def test_中央の買い目の欄は_型の買い目の行と合計で_注と注意は小さく添える() -> None:
    plain = _jra_card("馬単 6→8 100円（◎ の期待値 1.12）", 100)
    assert plain.footer.lines == ("馬単 6→8 100円（◎ の期待値 1.12）",) and plain.footer.total == "合計 100円" and plain.footer.notes == ()
    # 組ごとに選ぶ買い目の注と、危険な人気馬の注意は、買い目の行にせず小さく添える（合計は変わらない）
    noted = replace(plain, bet_note="※ 高配当のワイド・3連複は、組ごとの確率とオッズで選ぶ買い目なので、印の無い 1・3 も入る",
                    caution="注意: ○ 8 は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）")
    assert noted.footer.lines == plain.footer.lines and noted.footer.total == "合計 100円"
    assert noted.footer.notes == ("※ 高配当のワイド・3連複は、組ごとの確率とオッズで選ぶ買い目なので、印の無い 1・3 も入る",
                                  "注意: ○ 8 は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）")
    assert RaceImage().draw(noted).height > RaceImage().draw(plain).height
    # 買わないレースは「なし」と理由。注意があれば理由のあとに添える
    none = replace(_jra_card(bet_reason="型を判定できない"), caution="注意: ◎ 6 は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）")
    assert none.footer.none and none.footer.total == ""
    assert none.footer.notes == ("型を判定できない", "注意: ◎ 6 は、人気馬の予想では危険な人気馬（型の印を優先して、消 にしていない）")
