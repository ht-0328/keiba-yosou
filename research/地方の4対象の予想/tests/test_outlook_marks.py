"""見立ての印（notice/outlook_marks.py）のテスト。馬と数字は架空。"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import close_value  # noqa: E402
import decision  # noqa: E402
import outlook_marks  # noqa: E402

#: 勝つ確率は 1番がいちばん高く、8番がいちばん低い。人気も同じ順。1番が抜けて強い（型は 固い）。
CHANCES = (0.45, 0.17, 0.12, 0.10, 0.07, 0.05, 0.03, 0.01)
#: 上位が近い（型は 混戦）。
EVEN = (0.30, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.02)
#: 4番人気以下の勝つ確率の合計が 55%（型は 高配当狙い）。
BIG = (0.20, 0.15, 0.10, 0.19, 0.18, 0.12, 0.06)


def horses(chances: tuple[float, ...] = CHANCES, frames: tuple[int, ...] | None = None, odds: tuple[float, ...] | None = None) -> pd.DataFrame:
    """オッズを渡さなければ、どの馬も期待値が同じ（0.8）になるオッズ。"""
    size = len(chances)
    return pd.DataFrame({"horse_no": range(1, size + 1), "frame": frames or tuple(range(1, size + 1)), "rank": np.arange(1, size + 1, dtype=float),
                         "odds": odds or tuple(0.8 / chance for chance in chances), "p_win": chances})


def made(marks: dict[int, str], bets: list, target: str = base.BANEI) -> decision.Decision:
    return decision.Decision("2026010183190101", target, marks, bets, decision.NORMAL, "B", ["理由"])


def test_固いレースは_勝つ確率の順_1番人気も外さない() -> None:
    found = outlook_marks.shown(made({4: "◎", 1: "○", 2: "▲"}, [("単勝", 4, 0, 0, 100)]), horses())
    assert found == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}          # 買う馬（4番）は上の5頭にいるので、勝つ確率の印


def test_混戦は_期待値で選んだ買う馬が本命_残りは勝つ確率の順() -> None:
    found = outlook_marks.shown(made({4: "◎", 1: "○", 2: "▲"}, [("単勝", 4, 0, 0, 100)]), horses(EVEN))
    assert found == {4: "◎", 1: "○", 2: "▲", 3: "△", 5: "△"}


def test_混戦で見送りなら_勝てそうな馬のうち期待値の高い馬が本命() -> None:
    skipped = decision.Decision("2026010183190101", base.BANEI, {1: "◎", 2: "○"}, [], decision.SKIP, "", ["理由"])
    odds = (2.0, 6.0, 5.0, 30.0, 9.0, 12.0, 16.0, 40.0)                # 4番は期待値がいちばん高いが、勝つ確率が1番の半分に届かない
    assert outlook_marks.shown(skipped, horses(EVEN, odds=odds)) == {2: "◎", 1: "○", 3: "▲", 4: "△", 5: "△"}


def test_混戦で単勝の狙い馬がいれば_買う馬でなくその馬が本命_買う馬は星() -> None:
    table = horses(EVEN).assign(**{close_value.COLUMN: [0.8, 0.9, 1.1, 1.2, 1.0, 1.5, 1.35, np.nan]})          # 狙い馬は 6番
    judged = made({8: "◎", 1: "○"}, [("単勝", 8, 0, 0, 100)], base.SOUTH)
    assert outlook_marks.own_pick(judged, table) == 6
    assert outlook_marks.shown(judged, table) == {6: "◎", 1: "○", 2: "▲", 3: "△", 4: "△", 8: "☆"}
    skipped = decision.Decision("2026010144190101", base.SOUTH, {1: "◎"}, [], decision.SKIP, "", ["理由"])          # 見送りのレースでも、狙い馬がいれば本命
    assert outlook_marks.shown(skipped, table)[6] == "◎"


def test_大井の固いレースの単勝の狙い馬は_本命にせず_上の5頭にいなければ星() -> None:
    table = horses().assign(**{close_value.COLUMN: [0.8, 0.9, 1.1, 1.19, 1.0, 1.25, 1.21, np.nan]})          # 大井の線（1.2）を超えるのは 6番と 7番
    judged = decision.Decision("2026010144190101", base.SOUTH, {4: "◎"}, [("単勝", 4, 0, 0, 100)], decision.NORMAL, "B", ["理由"])          # 9〜10 文字目が大井の番号
    assert outlook_marks.shown(judged, table) == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△", 6: "☆"}
    assert outlook_marks.shown(dataclasses.replace(judged, race_id="2026010145190101"), table) == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}          # 川崎なら、狙い馬はいない
    even = horses(EVEN).assign(**{close_value.COLUMN: table[close_value.COLUMN]})
    assert outlook_marks.own_pick(judged, even) == 6 and outlook_marks.shown(judged, even)[6] == "◎"          # 混戦なら、狙い馬が本命


def test_南関東の固いレースには_単勝の狙い馬がいない_印は勝つ確率の順のまま() -> None:
    table = horses().assign(**{close_value.COLUMN: [0.8, 0.9, 1.1, 1.2, 1.0, 1.5, 1.35, np.nan]})
    found = outlook_marks.shown(made({4: "◎"}, [("単勝", 4, 0, 0, 100)], base.SOUTH), table)
    assert found == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}          # 線を超える 6番にも、☆ を付けない


def test_固いレースの単勝の狙い馬は_本命にせず_上の5頭にいなければ星() -> None:
    """固い型でも狙い馬を選ぶ対象（高知ファイナル）の印。"""
    table = horses().assign(**{close_value.COLUMN: [0.8, 0.9, 1.1, 1.2, 1.0, 1.5, 1.35, np.nan]})
    found = outlook_marks.shown(made({4: "◎"}, [("単勝", 4, 0, 0, 100)], base.KOCHI_FINAL), table)
    assert found == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△", 6: "☆"}
    near = table.assign(**{close_value.COLUMN: [0.8, 0.9, 1.6, 1.2, 1.0, 1.5, 1.35, np.nan]})          # 狙い馬（3番）が上の5頭にいれば、勝つ確率の印のまま
    assert outlook_marks.shown(made({4: "◎"}, [("単勝", 4, 0, 0, 100)], base.KOCHI_FINAL), near) == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}


def test_線を超える馬がいなければ_決めた方式の買う馬のまま() -> None:
    table = horses(EVEN).assign(**{close_value.COLUMN: [0.8, 0.9, 1.1, 1.2, 1.0, 1.29, 1.0, np.nan]})
    judged = made({4: "◎", 1: "○"}, [("単勝", 4, 0, 0, 100)], base.SOUTH)
    assert outlook_marks.own_pick(judged, table) == 4 and outlook_marks.shown(judged, table) == outlook_marks.shown(judged, horses(EVEN))


def test_交流重賞は_買う馬でなく期待値で本命を選ぶ() -> None:
    odds = (2.0, 4.0, 9.0, 30.0, 9.0, 12.0, 16.0, 40.0)                # 期待値は 3番（1.35）が、勝てそうな馬（1〜3番）の中でいちばん高い
    found = outlook_marks.shown(made({1: "◎", 2: "○"}, [("複勝", 1, 0, 0, 100)], base.GRADED), horses(EVEN, odds=odds))
    assert found == {3: "◎", 1: "○", 2: "▲", 4: "△", 5: "△"}


def test_高配当狙いは_人気馬に勝てそうな穴馬が本命() -> None:
    odds = (3.0, 5.0, 8.0, 5.0, 7.0, 9.0, 60.0)                         # 勝てそうな穴馬（4〜6番）の期待値は 5番がいちばん高い
    found = outlook_marks.shown(made({2: "◎", 1: "○"}, [("単勝", 2, 0, 0, 100)]), horses(BIG, odds=odds))
    assert found == {5: "◎", 1: "○", 4: "▲", 2: "△", 6: "△"}          # 買う馬（2番）は人気馬なので、穴馬を本命にする
    kept = outlook_marks.shown(made({6: "◎", 1: "○"}, [("単勝", 6, 0, 0, 100)]), horses(BIG, odds=odds))
    assert kept[6] == "◎"                                                # 買う馬が穴馬なら、その馬


def test_オッズが無ければ_型を決めずに勝つ確率の順() -> None:
    table = horses(EVEN).assign(odds=np.nan)
    assert outlook_marks.kind(made({4: "◎"}, [("単勝", 4, 0, 0, 100)]), table) is None
    assert outlook_marks.shown(made({4: "◎"}, [("単勝", 4, 0, 0, 100)]), table) == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}


def test_買う馬が上の5頭にいなければ_その馬は星() -> None:
    found = outlook_marks.shown(made({7: "◎", 1: "○", 2: "▲", 8: "☆"}, [("単勝", 7, 0, 0, 100)]), horses())
    assert found == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△", 7: "☆", 8: "☆"}


def test_買い目に入る馬には_必ず印がある() -> None:
    bets = [("3連単", 6, 1, 7, 100), ("3連単", 6, 7, 1, 100)]
    found = outlook_marks.shown(made({6: "◎", 1: "○", 7: "△", 8: "△"}, bets, base.KOCHI_FINAL), horses())
    assert found[6] == "☆" and found[7] == "注" and 8 not in found          # 8番は買い目に無いので、印が無くなる


def test_消は_上の5頭にいなければ消のまま_いれば勝つ確率の印() -> None:
    found = outlook_marks.shown(made({3: "◎", 2: "消", 6: "消", 7: "注"}, [("単勝", 3, 0, 0, 100)]), horses())
    assert found[2] == "○" and found[6] == "消" and found[7] == "注" and found[3] == "▲"


def test_枠の券種は_買う枠の印の馬に印が残る() -> None:
    frames = (1, 2, 3, 4, 5, 6, 7, 7)
    found = outlook_marks.shown(made({7: "◎", 1: "○", 8: "消"}, [("枠連", 1, 7, 0, 100)], base.SOUTH), horses(frames=frames))
    assert found[7] == "☆" and found[8] == "消" and found[1] == "◎"


def test_同じ確率なら人気の上の馬_次に馬番の小さい馬() -> None:
    table = horses((0.2, 0.2, 0.2, 0.2, 0.2)).assign(rank=[3.0, 1.0, 2.0, np.nan, np.nan])
    assert outlook_marks.order(table) == [2, 3, 1, 4, 5]


def test_勝つ確率が無ければ_決めた方式の印のまま() -> None:
    marks = {4: "◎", 1: "○"}
    table = horses().assign(p_win=np.nan)
    assert outlook_marks.shown(made(marks, [("単勝", 4, 0, 0, 100)]), table) == marks
