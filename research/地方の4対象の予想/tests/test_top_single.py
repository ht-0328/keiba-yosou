"""◎ の単勝の過去の成績の行（notice/top_single.py）のテスト。数字は架空。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import top_single  # noqa: E402


def spans(first: float, second: float, counts: tuple[int, int] = (200, 50)) -> list[dict]:
    return [{"name": "線を決めた期間", "count": counts[0], "rate": first, "hit": 0.2, "without5": first - 0.5},
            {"name": "確かめの期間", "count": counts[1], "rate": second, "hit": 0.2, "without5": second - 0.6}]


def test_言えることは_どの期間も線を超えたときだけ() -> None:
    assert top_single.verdict(spans(1.8, 1.6)) == "単勝で勝負できる（どの期間も 150% 以上）"
    assert top_single.verdict(spans(1.8, 1.3)) == "単勝を買える（どの期間も 120% 以上）"
    assert top_single.verdict(spans(1.8, 1.1)) == "通しでは 166%。ただし 120% に届かない期間がある（どの期間も 100% 以上）"
    assert top_single.verdict(spans(1.8, 0.9)) == "単勝は割に合わない（120% に届かない期間がある）"          # 100% を割る期間があれば、通しが良くても言わない
    assert top_single.verdict(spans(1.15, 1.1)) == "単勝は割に合わない（120% に届かない期間がある）"
    assert top_single.verdict(spans(2.5, 2.5, (200, 29))) == "頭数が少なくて、良し悪しは言えない"


def test_1行の文は_大きい当たりを除いた回収率も並べる() -> None:
    text = top_single.line("高配当狙い・単勝も買う", spans(1.8, 1.6))
    assert text == ("◎ の単勝の過去の成績（高配当狙い・単勝も買うの ◎）: 線を決めた期間 180%（大きい5件を除くと 130%・200頭）・確かめの期間 160%（大きい5件を除くと 100%・50頭）"
                    " → 単勝で勝負できる（どの期間も 150% 以上）")


def test_値の無い回収率は_線で書く() -> None:
    few = [{"name": "確かめの期間", "count": 5, "rate": 1.4, "hit": 0.2, "without5": float("nan")}]
    assert "大きい5件を除くと －・5頭" in top_single.line("高配当狙い・単勝も買う", few)


def test_単勝の狙い馬の成績の行は_見出しが変わる() -> None:
    text = top_single.line(top_single.AIMED, spans(1.3, 1.25))
    assert text.startswith("単勝の狙い馬の単勝の過去の成績: 線を決めた期間 130%") and text.endswith("→ 単勝を買える（どの期間も 120% 以上）")


def test_競馬場だけの決まりの成績は_名前と見出しに競馬場が付く(tmp_path: Path) -> None:
    single, place = top_single.aimed_key(top_single.AIMED, "大井"), top_single.aimed_key(top_single.AIMED_PLACE, "大井")
    assert (single, place) == ("単勝の狙い馬（大井）", "単勝の狙い馬・複勝（大井）") and top_single.aimed_key(top_single.AIMED) == top_single.AIMED
    assert top_single.aimed_parts(single) == (top_single.AIMED, "大井") and top_single.aimed_parts(place) == (top_single.AIMED_PLACE, "大井")
    assert top_single.aimed_parts(top_single.AIMED) == (top_single.AIMED, "") and top_single.aimed_parts(top_single.AIMED_PLACE) == (top_single.AIMED_PLACE, "")
    assert top_single.aimed_parts("混戦・単勝は買わない") is None
    assert top_single.line(single, spans(1.3, 1.25)) == top_single.line(top_single.AIMED, spans(1.3, 1.25)).replace("単勝の狙い馬の単勝の過去の成績", "単勝の狙い馬の単勝の過去の成績（大井）")
    assert top_single.line(place, spans(1.2, 1.1)).startswith("単勝の狙い馬の複勝の過去の成績（大井）: 線を決めた期間 120%（的中 20%・200頭）")
    file = tmp_path / "single.json"
    file.write_text(json.dumps({base.SOUTH: {top_single.AIMED: spans(1.4, 1.3), single: spans(1.9, 1.7), place: spans(1.2, 1.1)}}, ensure_ascii=False), encoding="utf-8")
    found = top_single.texts(base.SOUTH, file)
    assert found[single] == f"{top_single.line(single, spans(1.9, 1.7))}（{top_single.PLACE_NOTES[(base.SOUTH, '大井')]}）" and "全部の年" in found[single]          # 分けると決めた経緯の断りを添える
    assert found[place] == top_single.line(place, spans(1.2, 1.1)) and "大井" not in found[top_single.AIMED]


def test_狙い馬の複勝の成績の行は_的中の割合を並べて_100パーセントを超えるかだけを言う(tmp_path: Path) -> None:
    text = top_single.line(top_single.AIMED_PLACE, spans(1.2, 1.1))
    assert text == "単勝の狙い馬の複勝の過去の成績: 線を決めた期間 120%（的中 20%・200頭）・確かめの期間 110%（的中 20%・50頭） → 通しでは 118%（どの期間も 100% を超える）"
    assert top_single.line(top_single.AIMED_PLACE, spans(1.2, 0.95)).endswith("→ 通しでは 115%。ただし 100% に届かない期間がある")
    assert top_single.line(top_single.AIMED_PLACE, spans(1.2, 1.1, (200, 29))).endswith("→ 頭数が少なくて、良し悪しは言えない")
    file = tmp_path / "single.json"
    file.write_text(json.dumps({base.SOUTH: {top_single.AIMED: spans(1.4, 1.3), top_single.AIMED_PLACE: spans(1.2, 1.1)}}, ensure_ascii=False), encoding="utf-8")
    assert top_single.texts(base.SOUTH, file)[top_single.AIMED_PLACE] == text


def test_結果を見てから選んだ対象の狙い馬の行には_断りを添える(tmp_path: Path) -> None:
    file = tmp_path / "single.json"
    saved = {top_single.AIMED: spans(1.4, 1.3), "混戦・単勝は買わない": spans(1.3, 1.2)}
    file.write_text(json.dumps({base.KOCHI_FINAL: saved, base.SOUTH: saved, base.GRADED: saved}, ensure_ascii=False), encoding="utf-8")
    kochi, south, graded = top_single.texts(base.KOCHI_FINAL, file), top_single.texts(base.SOUTH, file), top_single.texts(base.GRADED, file)
    assert kochi[top_single.AIMED] == f"{south[top_single.AIMED]}（{top_single.AIMED_NOTES[base.KOCHI_FINAL]}）" and "下がる見込み" in kochi[top_single.AIMED]
    assert graded[top_single.AIMED] == f"{south[top_single.AIMED]}（{top_single.AIMED_NOTES[base.GRADED]}）" and "年に約 10 頭" in graded[top_single.AIMED]
    assert kochi["混戦・単勝は買わない"] == south["混戦・単勝は買わない"]          # 型ごとの ◎ の行には添えない


def test_数えた値を読む_無い対象と_頭数の無い分け方は出さない(tmp_path: Path) -> None:
    file = tmp_path / "single.json"
    file.write_text(json.dumps({base.BANEI: {"混戦・単勝も買う": spans(1.3, 1.2), "固い・単勝も買う": spans(1.3, 1.2, (10, 0))}}, ensure_ascii=False), encoding="utf-8")
    assert list(top_single.texts(base.BANEI, file)) == ["混戦・単勝も買う"]
    assert top_single.texts(base.SOUTH, file) == {} and top_single.texts(base.BANEI, tmp_path / "無い.json") == {}


def test_その馬の単勝が買い目にあるか() -> None:
    made = decision.Decision("2026010183190101", base.BANEI, {7: "◎", 1: "○"}, [("単勝", 7, 0, 0, 100), ("3連複", 1, 4, 7, 100)], decision.NORMAL, "B", ["理由"])
    assert top_single.bought(made, 7) and not top_single.bought(made, 1)
    assert top_single.key("混戦", True) == "混戦・単勝も買う" and top_single.key("固い", False) == "固い・単勝は買わない"
