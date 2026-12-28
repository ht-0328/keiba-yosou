"""並行記録の、判断のファイル・台帳・研究の買い目との照合・成績の表を確かめる（合成データだけ）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import live_candidates  # noqa: E402
import money  # noqa: E402
import p09_compare  # noqa: E402
import p10_ledger  # noqa: E402
import p11_report  # noqa: E402
import places  # noqa: E402
import record_files  # noqa: E402
from ledger import Ledger  # noqa: E402
from race_record import FAILED, RaceRecord  # noqa: E402

NOW = datetime(2027, 1, 5, 9, 0)
BET = ["race_id", "ticket", "a", "b", "c", "stake"]
R1, R2, R3, R4 = "2026122844120101", "2026122944120201", "2026123044120301", "2026123044120302"
WIN = ("単勝", 1, 0, 0, 100)


def record(race: str, bets, kind=decision.NORMAL, date="2026-12-28") -> RaceRecord:
    return RaceRecord(race, date, kind, "A", {1: "◎"}, bets, ["理由"])


def made(race: str, bets, kind=decision.NORMAL) -> decision.Decision:
    return decision.Decision(race, base.SOUTH, {1: "◎", 2: "○"}, bets, kind, "A", ["理由"])


def races_table() -> pd.DataFrame:
    """南関東の4レース（12/28・12/29・12/30 に2つ）。最後の1つは中止。"""
    rows = [(R1, "2026-12-28", "7"), (R2, "2026-12-29", "7"), (R3, "2026-12-30", "7"), (R4, "2026-12-30", "9")]
    return pd.DataFrame(rows, columns=["race_id", "date", "stage"]).assign(target=base.SOUTH, venue="44", name="", grade="")


def book_of(payouts: list[tuple], sold: list[tuple[str, str]]) -> money.Book:
    return money.Book(pd.DataFrame(payouts, columns=[*BET[:5], "payout"]), pd.DataFrame(columns=["race_id", "number", "kind"]), pd.DataFrame(sold, columns=["race_id", "ticket"]).assign(sold=1))


def cells(text: str, title: str, heading: str = "") -> list[str]:
    """成績の表の、``heading`` の見出しよりあとで最初に ``title`` で始まる行のマス。"""
    lines = text.splitlines()
    start = lines.index(heading) if heading else 0
    return [cell.strip() for cell in next(line for line in lines[start:] if line.startswith(f"| {title} |")).split("|")[1:-1]]


def test_台帳は足すだけで_あとの計算が違っても書き換えない(tmp_path):
    book = Ledger(tmp_path, "abc", NOW)
    first = [record("r1", [WIN, ("馬連", 1, 2, 0, 200)]), record("r2", [], decision.SKIP)]
    assert book.add(places.MAIN_METHOD, base.SOUTH, 14, first) == (2, 0)
    before = (tmp_path / "台帳.csv").read_bytes()
    assert book.add(places.MAIN_METHOD, base.SOUTH, 14, [record("r1", [("馬連", 1, 2, 0, 200), WIN]), first[1]]) == (0, 0)          # 並び順だけの違いは、同じ買い目
    again = [record("r1", [("単勝", 3, 0, 0, 100)]), record("r3", [("単勝", 2, 0, 0, 100)])]
    assert book.add(places.MAIN_METHOD, base.SOUTH, 14, again) == (1, 1)
    assert (tmp_path / "台帳.csv").read_bytes().startswith(before)
    table = book.read()
    assert table.loc[table["race_id"] == "r1", ["券種", "a", "b", "金額"]].values.tolist() == [["単勝", 1, 0, 100], ["馬連", 1, 2, 200]]
    book.add(places.MAIN_METHOD, base.SOUTH, 14, again)
    assert len(book.gaps()) == 1                                                             # 同じ食い違いは、くり返し書かない
    assert book.add(places.MAIN_METHOD, base.SOUTH, 12, first) == (2, 0)                       # 買う時刻が違えば、別に数える


def test_あとから加わった方式は_初日より前のレースを足さない(tmp_path):
    book = Ledger(tmp_path, "abc", NOW)
    assert book.add("案", base.SOUTH, 14, [record("r1", [WIN]), record("r2", [WIN], date="2026-12-30")], first_day="2026-12-29") == (1, 0)
    assert book.read()["race_id"].tolist() == ["r2"]


def test_ほかの対象の名前で書いてあるレースは_二重に足さない(tmp_path):
    book = Ledger(tmp_path, "abc", NOW)
    assert book.add(places.MAIN_METHOD, base.SOUTH, 14, [record("r1", [WIN])]) == (1, 0)
    # 対象の区分があとで変わって、同じレースが交流重賞として届いた。買い目が違っても、足さないし、食い違いにもしない
    assert book.add(places.MAIN_METHOD, base.GRADED, 14, [record("r1", [("単勝", 2, 0, 0, 100)]), record("r2", [WIN])]) == (1, 0)
    assert book.read()[["対象", "race_id"]].values.tolist() == [[base.SOUTH, "r1"], [base.GRADED, "r2"]]
    assert book.gaps().empty


def test_候補の初日は_初めて足す回に_決めた方式がまだ記録していない最初の日():
    before = pd.DataFrame({"方式": places.MAIN_METHOD, "対象": base.SOUTH, "開催日": ["2026-12-28", "2026-12-30"]})
    saved: dict[str, str] = {}
    assert p10_ledger.first_day(places.MAIN_METHOD, base.SOUTH, before, saved) == places.START
    assert p10_ledger.first_day(places.CURRENT_METHOD, base.SOUTH, before, saved) == places.START
    assert p10_ledger.first_day("案", base.SOUTH, before, saved) == "2026-12-31"
    assert p10_ledger.first_day("案", base.GRADED, before, saved) == places.START              # その対象のレースが、まだ1つも台帳に無い
    later = pd.concat([before, before.assign(開催日="2027-01-05")])
    assert p10_ledger.first_day("案", base.SOUTH, later, saved) == "2026-12-31"                 # 一度決めた初日は変えない
    assert saved == {f"案|{base.SOUTH}": "2026-12-31", f"案|{base.GRADED}": places.START}


def test_初日より前の買い目と判断したレースは_比べるために残す():
    races = {"a": "2026-12-27", "b": "2026-12-27", "c": "2026-12-28"}
    decisions = [made("a", [WIN, ("馬連", 1, 2, 0, 200)]), made("b", [], decision.SKIP), made("c", [WIN])]
    assert record_files.past_bets(races, decisions)[["race_id", "date", "ticket", "a", "b", "stake"]].values.tolist() == [["a", "2026-12-27", "単勝", 1, 0, 100], ["a", "2026-12-27", "馬連", 1, 2, 200]]
    assert record_files.past_races(races, decisions) == ["a", "b"]


def test_前の回の判断のファイルは_対象か方式を選んで消せる(tmp_path):
    names = [f"決めた方式-{base.SOUTH}-K14.json", f"案-{base.SOUTH}-K14.json", f"{places.CURRENT_METHOD}-{base.SOUTH}-K10.json", f"決めた方式-{base.BANEI}-K14.json"]
    for name in names:
        (tmp_path / name).write_text("[]", encoding="utf-8")
    record_files.clear(base.SOUTH, keep=places.CURRENT_METHOD, folder=tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(names[2:])
    record_files.clear(only=places.CURRENT_METHOD, folder=tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == [names[3]]


def test_判断のファイルは_方式と対象と買う時刻を名前から読む(tmp_path):
    (tmp_path / f"案-その2-{base.SOUTH}-K12.json").write_text(json.dumps([record(R1, [WIN]).saved()]), encoding="utf-8")
    assert record_files.read_all(tmp_path) == [("案-その2", base.SOUTH, 12, [record(R1, [WIN])])]
    (tmp_path / "案-無い対象-K12.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="対象の名前"):
        record_files.read_all(tmp_path)


def bets(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=BET)


def test_研究の買い目との違いは_レースごとに数え_順番の無い券種は並びを問わない():
    research = bets([("r1", "馬連", 2, 1, 0, 100), ("r1", "単勝", 3, 0, 0, 100), ("r2", "3連複", 5, 1, 3, 100), ("r3", "単勝", 1, 0, 0, 100), ("r4", "馬単", 1, 2, 0, 100)])
    rebuilt = bets([("r1", "単勝", 3, 0, 0, 100), ("r1", "馬連", 1, 2, 0, 100), ("r2", "3連複", 1, 3, 5, 200), ("r4", "馬単", 2, 1, 0, 100), ("r5", "単勝", 1, 0, 0, 100), ("r9", "単勝", 1, 0, 0, 100)])
    found = p09_compare.compare(research, rebuilt, {"r1", "r2", "r3", "r4", "r5"})
    # r2 は金額が違う。r4 は順番のある券種の並びが違う。r9 は、研究のときは対象でなかったレース
    assert found == {"同じ": ["r1"], "買い目が違う": ["r2", "r4"], "研究だけが買った": ["r3"], "作り直しだけが買った": ["r5"], "研究に無かったレース": ["r9"]}
    assert p09_compare.compare(bets([("r1", "単勝", 1, 0, 0, 100)]), bets([]), {"r1"})["研究だけが買った"] == ["r1"]          # 順番の無い券種が1つも無くても、買い目が空でも動く


def test_買い目の違いは_金額だけか_券種や番号もかを分けて数える():
    research = bets([("r1", "馬連", 2, 1, 0, 100), ("r2", "単勝", 3, 0, 0, 100), ("r3", "単勝", 1, 0, 0, 100), ("r3", "枠連", 1, 2, 0, 100)])
    rebuilt = bets([("r1", "馬連", 1, 2, 0, 300), ("r2", "単勝", 4, 0, 0, 100), ("r3", "単勝", 1, 0, 0, 100)])
    assert p09_compare.amount_only(research, rebuilt, ["r1", "r2", "r3"]) == ["r1"]          # r2 は番号が違う。r3 は券種が1つ足りない
    found = {"買い目が違う": ["20261201a", "20261201b", "20261202c"], p09_compare.AMOUNT_ONLY: ["20261201a"], "研究だけが買った": ["20261203d"], "作り直しだけが買った": [], "研究に無かったレース": []}
    assert p09_compare.split(found, "買い目が違う") == "。うち 金額だけが違う 1・券種や番号も違う 2"
    assert p09_compare.split(found, "研究だけが買った") == ""
    out = p09_compare.text([], {"南関東・14分前": found})
    assert "買い目が違う: 3 レース（開催日 20261201〜20261202・2 日）。うち 金額だけが違う 1・券種や番号も違う 2。例 " in out
    assert out.rstrip("\n").endswith(p09_compare.CAUSE[-1])                                  # 表の下に、南関東の作り直し方の注記


def test_作り直していないレースは_違いに数えない(tmp_path, monkeypatch):
    research, rebuilt = tmp_path / "研究", tmp_path / "照合"
    (research / "data").mkdir(parents=True)
    rebuilt.mkdir()
    monkeypatch.setattr(places, "ORIGINAL", research)
    monkeypatch.setattr(record_files, "PAST", rebuilt)
    assert p09_compare.one(base.BANEI, 14) is None                                           # まだ作り直していない
    pd.DataFrame({"race_id": ["r1", "r2", "r3"], "target": base.BANEI}).to_parquet(research / "data" / "races.parquet")
    bets([("r1", "単勝", 1, 0, 0, 100), ("r2", "単勝", 1, 0, 0, 100)]).to_parquet(research / "data" / f"bets-{base.BANEI}-最後-K14.parquet")
    bets([("r2", "単勝", 1, 0, 0, 100)]).to_parquet(rebuilt / f"{base.BANEI}-K14.parquet")
    (rebuilt / f"{base.BANEI}-K14-判断したレース.json").write_text(json.dumps(["r2", "r3"]), encoding="utf-8")
    row, found = p09_compare.one(base.BANEI, 14)
    assert dict(zip(p09_compare.HEAD, row)) == {"対象": base.BANEI, "分前": 14, "研究で買ったレース": 2, "作り直していない": 1, "作り直しで買ったレース": 1, "同じ": 1, "買い目が違う": 0,
                                                "研究だけが買った": 0, "作り直しだけが買った": 0, "研究に無かったレース": 0}
    assert found["同じ"] == ["r2"]


def ledger_for_report(folder: Path) -> pd.DataFrame:
    """決めた方式は3日とも買う。今の方式は1日目を見送り、あとは通知の記録なし。候補は2日目から。3日目の1レースは結果がまだ無く、もう1レースは中止。"""
    held = Ledger(folder, "abc", NOW)
    held.add(places.MAIN_METHOD, base.SOUTH, 14, [record(R1, [WIN]), record(R2, [("単勝", 2, 0, 0, 100)], date="2026-12-29"), record(R3, [WIN], date="2026-12-30"), RaceRecord.failed(R4, "2026-12-30", "中止")])
    held.add(places.CURRENT_METHOD, base.SOUTH, 10, [record(R1, [], decision.SKIP), *[RaceRecord.failed(race, day, "通知の記録が無い") for race, day in ((R2, "2026-12-29"), (R3, "2026-12-30"), (R4, "2026-12-30"))]])
    held.add("案", base.SOUTH, 14, [record(R1, [WIN]), record(R2, [WIN], date="2026-12-29")], first_day="2026-12-29")
    return held.read()


def test_成績は台帳の買い目だけを精算し_決めた方式と今の方式と候補を同じ表に並べる(tmp_path):
    book = book_of([(R1, "単勝", 1, 0, 0, 300), (R2, "単勝", 1, 0, 0, 200)], [(R1, "単勝"), (R2, "単勝")])
    text = p11_report.text(ledger_for_report(tmp_path), races_table(), book, "2026-12-31")
    head = p11_report.HEAD
    main = dict(zip(head, cells(text, "決めた方式", f"### {base.SOUTH}")))
    # 4レースのうち、結果があるのは2つ（1つは結果待ち、1つは中止）。300 円の払戻 ÷ 200 円
    assert (main["初日"], main["レース"], main["結果待ち"], main["買った"], main["作れない"], main["的中率"], main["回収率"]) == ("2026-12-28", "4", "1", "2", "1", "50.0%", "150.0%")
    now = dict(zip(head, cells(text, places.CURRENT_METHOD, f"### {base.SOUTH}")))
    assert (now["分前"], now["レース"], now["買った"], now["見送り"], now["作れない"], now["回収率"]) == ("10", "4", "0", "1", "3", "－")
    late = dict(zip(head, cells(text, "案", f"### {base.SOUTH}")))
    assert (late["初日"], late["レース"], late["回収率"]) == ("2026-12-29", "1", "200.0%")
    same = dict(zip(head, cells(text, p11_report.SAME_RACES, f"### {base.SOUTH}")))
    assert (same["レース"], same["回収率"]) == ("1", "0.0%")                                   # 候補と同じレース（2日目）だけで数えた、決めた方式
    assert text.count(f"| {p11_report.SAME_RACES} |") == 1                                     # レースが同じ方式（今の方式）には添えない
    assert dict(zip(head, cells(text, "4対象合計・決めた金額")))["回収率"] == "150.0%"
    assert p11_report.EMPTY in text and "中止" in text                                         # レースのまだ無い対象も、見出しを出す


def test_台帳が空でも_成績の表は書ける(tmp_path):
    text = p11_report.text(Ledger(tmp_path, "abc", NOW).read(), races_table(), book_of([], []), "2026-12-31")
    assert "まだレースがありません" in text


def test_発売の無い券種の買い目は_数えずに点数を出す(tmp_path):
    held = Ledger(tmp_path, "abc", NOW)
    held.add(places.CURRENT_METHOD, base.SOUTH, 10, [record(R1, [WIN, ("ワイド", 1, 2, 0, 100)]), record(R3, [("ワイド", 1, 2, 0, 100)], date="2026-12-30")])
    book = book_of([(R1, "単勝", 1, 0, 0, 300)], [(R1, "単勝")])
    table, unsold = p11_report.sellable(held.read(), book)
    assert unsold == 1                                                                       # 結果のまだ無いレース（R3）は、発売の表が無いので、そのまま
    assert table[["race_id", "券種", "金額"]].values.tolist() == [[R1, "単勝", 100], [R1, "", 0], [R3, "ワイド", 100]]
    with pytest.raises(ValueError, match="発売の無い券種"):
        p11_report.text(held.read(), races_table(), book, "2026-12-31")
    assert dict(zip(p11_report.HEAD, cells(p11_report.text(table, races_table(), book, "2026-12-31"), places.CURRENT_METHOD)))["回収率"] == "300.0%"


def test_記録の様子は_結果待ち_照合_食い違い_発売の無い買い目_候補の失敗を出す(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "PENDING", tmp_path / "結果待ちの日.json")
    monkeypatch.setattr(p09_compare, "FOUND", tmp_path / "違い.json")
    monkeypatch.setattr(live_candidates, "FAILURES", tmp_path / "候補の失敗.json")
    quiet = p11_report.notes(Ledger(tmp_path, "abc", NOW).gaps())
    assert "なし" in quiet[0] and "まだ比べていない" in quiet[1] and quiet[2].endswith(": 0") and quiet[4].endswith("なし")
    places.PENDING.write_text(json.dumps(["2026-12-29"]), encoding="utf-8")
    p09_compare.FOUND.write_text(json.dumps({"南関東・14分前": {"買い目が違う": ["a", "b"], "研究だけが買った": ["c"], "作り直しだけが買った": [], "研究に無かったレース": ["z"]}}), encoding="utf-8")
    live_candidates.FAILURES.write_text(json.dumps({base.SOUTH: {"案": "14分前: 例外"}}, ensure_ascii=False), encoding="utf-8")
    book = Ledger(tmp_path, "abc", NOW)
    book.add(places.MAIN_METHOD, base.SOUTH, 14, [record("r1", [WIN])])
    book.add(places.MAIN_METHOD, base.SOUTH, 14, [record("r1", [("単勝", 2, 0, 0, 100)])])
    lines = p11_report.notes(book.gaps(), 3)
    assert "2026-12-29" in lines[0] and "違いのあるレース 3" in lines[1] and lines[2].endswith(f": 1（{base.SOUTH} 1）") and "3 点" in lines[3] and f"{base.SOUTH}・案（14分前: 例外）" in lines[4]


def test_作れないレースの数え方は_台帳の種類のまま():
    assert FAILED == "作れない" and p11_report.counts(pd.DataFrame({"race_id": ["a", "a", "b"], "種類": ["通常", "通常", FAILED]})) == {"通常": 1, FAILED: 1}
