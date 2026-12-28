"""並行記録の、改善の候補を読む口（live_candidates.py）と、今の方式を通知の記録から読む部品（current_live.py）を確かめる（合成データだけ）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import base  # noqa: E402
import current_live  # noqa: E402
import decision  # noqa: E402
import live_candidates  # noqa: E402
import places  # noqa: E402
import record_files  # noqa: E402

DAY = "2026-12-28"
RACES = ("2026122844120101", "2026122844120102", "2026122844120103")
FUNCTION = "def same(minutes, given):\n    return [], {}\n\n\n"


def made(race: str, target: str, bets, kind=decision.NORMAL) -> decision.Decision:
    return decision.Decision(race, target, {1: "◎"}, bets, kind, "", ["理由"])


OK = made("r1", base.SOUTH, [("単勝", 1, 0, 0, 100)])


def good(minutes: int, given: str) -> tuple[list, dict]:
    return [OK], {"r2": "オッズが無い"}


def broken(minutes: int, given: str) -> tuple[list, dict]:
    raise KeyError("列が無い")


def twice(minutes: int, given: str) -> tuple[list, dict]:
    return [OK, OK], {}


def as_set(minutes: int, given: str) -> tuple[list, set]:
    return [OK], {"r3"}


def problems(target: str, bets, kind=decision.NORMAL) -> list[str]:
    return live_candidates.output_problems(target, [made("r1", target, bets, kind)], {})


def test_候補のファイルが無ければ_何も読まない(tmp_path):
    assert live_candidates.load(tmp_path, (places.MAIN_METHOD,)) == ({}, {})


def test_候補は3つまでで_名前が重なるものと関数でないものは使わない(tmp_path):
    names = "{'案1': same, '案2': same, '決めた方式': same, '案3': 1, '案4': same, '案5': same, '悪い/名前': same}"
    (tmp_path / live_candidates.FILE).write_text(FUNCTION + f"CANDIDATES = {names}\n", encoding="utf-8")
    usable, refused = live_candidates.load(tmp_path, (places.MAIN_METHOD, places.CURRENT_METHOD))
    assert list(usable) == ["案1", "案2", "案4"] and usable["案1"](14, "入力") == ([], {})
    assert refused == {"決めた方式": "同じ名前の方式がもうある", "案3": "関数でない", "案5": "候補は 3 つまで", "悪い/名前": "方式の名前に使えない文字があるか、長すぎる"}


def test_読み込めない候補のファイルは_理由を残して続ける(tmp_path):
    (tmp_path / live_candidates.FILE).write_text("import この名前の部品は無い\n", encoding="utf-8")
    usable, refused = live_candidates.load(tmp_path, ())
    assert usable == {} and "読み込めない" in refused[live_candidates.FILE]
    (tmp_path / live_candidates.FILE).write_text("X = 1\n", encoding="utf-8")                   # CANDIDATES が無い
    assert "読み込めない" in live_candidates.load(tmp_path, ())[1][live_candidates.FILE]


def test_対象ごとの候補のファイルは_同じ名前でも混ざらない(tmp_path):
    for name in ("graded", "kochi"):
        (tmp_path / name).mkdir()
        (tmp_path / name / live_candidates.FILE).write_text(FUNCTION + f"CANDIDATES = {{'{name}の案': same}}\n", encoding="utf-8")
    assert [list(live_candidates.load(tmp_path / name, ())[0]) for name in ("graded", "kochi")] == [["gradedの案"], ["kochiの案"]]


def test_候補の返したものが決まりに合わなければ_記録しない():
    assert live_candidates.output_problems(base.SOUTH, [OK], {}) == [] and live_candidates.output_problems(base.SOUTH, [OK], {"r9"}) == []
    assert live_candidates.output_problems(base.SOUTH, "判断でない", {}) == ["判断の一覧（decision.Decision の並び）を返していない"]
    assert live_candidates.output_problems(base.SOUTH, [OK], None) == ["作れなかったレース（race_id → 理由）を返していない"]
    assert live_candidates.output_problems(base.SOUTH, [OK, OK], {}) == ["同じレースの判断が2つある"]
    assert live_candidates.output_problems(base.BANEI, [OK], {}) == ["ほかの対象の判断が混ざっている"]
    assert problems(base.SOUTH, [], decision.SKIP) == []                                      # 選べる対象は、見送ってよい
    assert problems(base.GRADED, [], decision.SKIP) == ["必ず買い目を出す対象なのに、見送りのレースがある"]
    assert problems(base.KOCHI_FINAL, [], decision.SKIP) == ["必ず買い目を出す対象なのに、見送りのレースがある"]
    assert problems(base.SOUTH, []) == ["見送りなのに買い目がある、または買うのに買い目が無い"]
    assert problems(base.SOUTH, [("単勝", 1, 0, 0, 100)], decision.SKIP) == ["見送りなのに買い目がある、または買うのに買い目が無い"]
    for bad in (("単勝", 1, 0, 0, 150), ("単勝", 1, 0, 0, 0), ("無い券種", 1, 0, 0, 100), ("単勝", 0, 0, 0, 100), ("単勝", 1, 0, 100), ("単勝", "x", 0, 0, 100)):
        assert problems(base.SOUTH, [bad]) == ["買い目の形がおかしい（券種・番号・100 円単位の金額）"]


def test_候補が失敗しても_ほかの候補は記録する(monkeypatch):
    saved = []
    monkeypatch.setattr(record_files, "save", lambda *words: saved.append(words))
    failed = live_candidates.record(base.SOUTH, 14, {"良い": good, "例外": broken, "同じレース2つ": twice, "集まりで返す": as_set}, ("入力",))
    assert saved == [("良い", base.SOUTH, 14, [OK], {"r2": "オッズが無い"}), ("集まりで返す", base.SOUTH, 14, [OK], {"r3": record_files.NO_REASON})]
    assert set(failed) == {"例外", "同じレース2つ"} and "KeyError" in failed["例外"] and failed["同じレース2つ"] == "14分前: 同じレースの判断が2つある"


def test_候補の失敗は_対象ごとに書き直す(tmp_path):
    path = tmp_path / "作業" / "候補の失敗.json"
    live_candidates.note(base.SOUTH, {"案": "理由"}, path)
    live_candidates.note(base.BANEI, {"別の案": "別の理由"}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {base.SOUTH: {"案": "理由"}, base.BANEI: {"別の案": "別の理由"}}
    live_candidates.note(base.SOUTH, {}, path)                                                # 直ったら、前の回の失敗を消す
    assert json.loads(path.read_text(encoding="utf-8")) == {base.BANEI: {"別の案": "別の理由"}}


def write(folder: Path, name: str, body: dict) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")


def test_地方の通知の記録から_書いてある組だけを買い目にする(tmp_path):
    buy = {"馬番": 3, "相手": [1, 5], "馬単の相手": [1], "3連単の2着": [1], "ワイドと馬連の相手": [5]}
    write(tmp_path, f"地方/{DAY}/{RACES[0]}.直前.json", {"買う馬": [buy]})
    write(tmp_path, f"地方/{DAY}/{RACES[1]}.直前.json", {"買う馬": []})
    found, missing = current_live.decisions(base.SOUTH, dict.fromkeys(RACES, DAY), tmp_path)
    assert [(one.race_id, one.target, one.kind) for one in found] == [(RACES[0], base.SOUTH, decision.NORMAL), (RACES[1], base.SOUTH, decision.SKIP)]
    assert found[0].bets == [("単勝", 3, 0, 0, 100), ("馬単", 3, 1, 0, 100), ("3連単", 3, 1, 5, 100), ("ワイド", 3, 5, 0, 100), ("馬連", 3, 5, 0, 100), ("3連複", 3, 5, 1, 100)]
    assert found[1].bets == [] and found[1].reasons == [current_live.NO_BETS]
    assert missing == {RACES[2]: current_live.NO_RECORD}                                      # 通知の出なかったレースは、消さずに「作れない」で残す
    assert live_candidates.output_problems(base.SOUTH, found, missing) == []


def test_高知ファイナルとばんえいは_専用の記録を読む(tmp_path):
    write(tmp_path, f"地方/{DAY}/{RACES[0]}.高知ファイナル.json", {"買い目": {"馬連": [[1, 2]], "3連単": [[1, 2, 3]], "単勝": [[4]]}})
    write(tmp_path, f"地方/{DAY}/{RACES[0]}.直前.json", {"買う馬": [{"馬番": 9}]})                    # 高知ファイナルは、ふつうの買い目のほうは読まない
    kochi, _ = current_live.decisions(base.KOCHI_FINAL, {RACES[0]: DAY}, tmp_path)
    assert kochi[0].bets == [("馬連", 1, 2, 0, 100), ("3連単", 1, 2, 3, 100), ("単勝", 4, 0, 0, 100)]
    write(tmp_path, f"ばんえい/{DAY}/{RACES[1]}.json", {"picks": [{"order": [1, 2, 3]}, {"order": [1, 3, 2]}]})
    write(tmp_path, f"ばんえい/{DAY}/{RACES[2]}.json", {"picks": []})
    banei, missing = current_live.decisions(base.BANEI, dict.fromkeys(RACES, DAY), tmp_path)
    assert [one.bets for one in banei] == [[("3連単", 1, 2, 3, 100), ("3連単", 1, 3, 2, 100)], []] and banei[1].kind == decision.SKIP
    assert missing == {RACES[0]: current_live.NO_RECORD}
    assert (current_live.NAME, current_live.MINUTES) == (places.CURRENT_METHOD, 10)
