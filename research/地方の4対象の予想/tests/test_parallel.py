"""並行記録（analysis/parallel/）: 置き場の切り替え・写し・台帳・オッズの一覧・記録だけの候補・成績の表を確かめる（合成データだけ）。"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import zlib
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import base  # noqa: E402
import decide_banei  # noqa: E402
import decision  # noqa: E402
import p01_prepare  # noqa: E402
import p02_copy_db  # noqa: E402
import p03_extract  # noqa: E402
import p04_missing_odds  # noqa: E402
import p06_abilities  # noqa: E402
import p07_fragments  # noqa: E402
import places  # noqa: E402
import raw_odds  # noqa: E402
import record_files  # noqa: E402
import rough_single  # noqa: E402
import run  # noqa: E402
import strategy  # noqa: E402
from race_record import FAILED, RaceRecord  # noqa: E402

SHOW = "import json, sys; sys.path.insert(0, sys.argv[1]); import base, common, final_gate; print(json.dumps([str(p) for p in (base.REPORTS, base.DATA, base.NV_COPY, common.DATA, common.LOGS, common.FACTS, common.FEATURES, final_gate.FOLDER)] + [base.PERIODS, base.FINAL_FROM, common.TEST_FROM]))"


def settings(end: str | None) -> list:
    env = {name: value for name, value in os.environ.items() if name != "LOCAL4_PARALLEL"} | ({"LOCAL4_PARALLEL": end} if end is not None else {}) | {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    # 見張りの一覧に載せないように、テストの中として読み込む
    done = subprocess.run([sys.executable, "-c", "import sys, types; sys.modules['pytest'] = types.ModuleType('pytest'); " + SHOW, str(ANALYSIS)], env=env, capture_output=True, stdin=subprocess.DEVNULL, encoding="utf-8")
    if done.returncode:
        raise ValueError(done.stderr)
    return json.loads(done.stdout)


def test_環境変数が無いときの置き場と期間は_前と同じ():
    reports = base.PROJECT / "reports"
    new, old = reports / "地方の4対象の予想", reports / "地方の予想の作り直し"
    for end in (None, ""):
        *paths, periods, final, test = settings(end)
        assert paths == [str(p) for p in (new, new / "data", old / "data" / "nvdata-copy.duckdb", old / "data", old / "logs", old / "data" / "facts-20261226.parquet", old / "data" / "features.parquet", new / "最後の評価")]
        assert periods == {"交流重賞": {"作る": ["2020-01-01", "2024-07-01"], "選ぶ": ["2024-07-01", "2026-04-01"], "最後": ["2026-04-01", "2026-12-28"]},
                           "高知ファイナル": {"作る": ["2020-01-01", "2024-07-01"], "選ぶ": ["2024-07-01", "2026-04-01"], "最後": ["2026-04-01", "2026-12-28"]},
                           "ばんえい": {"作る": ["2024-01-01", "2025-07-01"], "選ぶ": ["2025-07-01", "2026-04-01"], "最後": ["2026-04-01", "2026-12-28"]},
                           "南関東": {"作る": ["2024-07-01", "2025-07-01"], "選ぶ": ["2025-07-01", "2026-04-01"], "最後": ["2026-04-01", "2026-12-28"]}}
        assert (final, test) == ("2026-04-01", "2026-04-01")


def test_並行記録では_置き場は全部写しの下で_動くのは最後の終わりだけ():
    plain, moved = settings(None), settings("2027-01-05")
    work = base.PROJECT / "reports" / "地方の4対象の予想" / "並行記録" / "作業"
    assert all(Path(path).is_relative_to(work) for at, path in enumerate(moved[:8]) if at != 4)
    assert moved[4] == plain[4]                          # 見張りの一覧は、本物の置き場のまま
    for target, spans in moved[8].items():
        assert spans == plain[8][target] | {"最後": ["2026-04-01", "2027-01-05"]}
    assert moved[9:] == plain[9:]


def test_日付の形がおかしければ_止まる():
    with pytest.raises(ValueError, match="isoformat"):
        settings("2027-1-5x")


def test_環境変数なしでは_どの段も始まらない():
    with pytest.raises(SystemExit, match="LOCAL4_PARALLEL"):
        places.must_be_parallel()


def test_本物の門を開けた対象だけ_並行記録を始める(tmp_path):
    assert not places.opened("南関東", tmp_path)
    (tmp_path / "開けた記録.csv").write_text("2026-12-28 20:00:00,交流重賞,abc,親\n", encoding="utf-8")
    assert places.opened("交流重賞", tmp_path) and not places.opened("南関東", tmp_path)


def test_買い目の表まで出来た対象だけを_終わったとみなす(tmp_path):
    (tmp_path / "最後の評価").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "最後の評価" / "開けた記録.csv").write_text("".join(f"2026-12-28 20:00:00,{target},abc,親\n" for target in base.TARGETS), encoding="utf-8")
    assert places.unfinished(tmp_path) == list(base.TARGETS)
    for target in base.TARGETS[:3]:
        (tmp_path / "data" / f"bets-{target}-最後-K14.parquet").write_bytes(b"")
    assert places.unfinished(tmp_path) == [base.SOUTH]


def test_写しは_時刻もそのままで_もうあるものは上書きしない(tmp_path):
    source, goal = tmp_path / "元", tmp_path / "作業"
    (source / "data").mkdir(parents=True)
    (source / "data" / "a.json").write_text("1", encoding="utf-8")
    os.utime(source / "data" / "a.json", (1_700_000_000, 1_700_000_000))
    pairs = p01_prepare.plan(source, goal, {"data": ("*.json",)})
    assert p01_prepare.copy(pairs, fresh=False) == 1
    assert (goal / "data" / "a.json").stat().st_mtime == 1_700_000_000
    (goal / "data" / "a.json").write_text("作業で変えた", encoding="utf-8")
    assert p01_prepare.copy(pairs, fresh=False) == 0
    assert (source / "data" / "a.json").read_text(encoding="utf-8") == "1"
    with pytest.raises(FileNotFoundError):
        p01_prepare.plan(source, goal, {"data": ("無い.parquet",)})


def test_決めた方式の文書が変わったら_止まる(tmp_path):
    pair = (tmp_path / "元.md", tmp_path / "決めた方式-南関東.md")
    pair[0].write_text("a", encoding="utf-8")
    pair[1].write_text("b", encoding="utf-8")
    with pytest.raises(SystemExit, match="決めた方式"):
        p01_prepare.same_plans([pair])


def test_通知や取り込みが動いていたら_元DBを写さない():
    night, done = datetime(2027, 1, 5, 22, 0), ["12:00:00 地方の成績: 投稿しました", None]
    assert p02_copy_db.reasons_to_wait([], done, night, journal=False) == []
    assert p02_copy_db.reasons_to_wait(["python -m nvstore.cli fetch-history --keys a", "python -m nvstore.cli record-odds --out b"], done, night, journal=False) == []
    assert p02_copy_db.reasons_to_wait(["python.exe tools/発走前の通知/notify.py --local"], done, night, journal=False)
    assert p02_copy_db.reasons_to_wait([r"C:\x\nvstore.exe sync"], done, night, journal=False)
    assert p02_copy_db.reasons_to_wait(["python -m nvstore.cli rt --dataspec 0B41"], done, night, journal=False)
    assert p02_copy_db.reasons_to_wait(["uv run jvstore sync"], done, night, journal=False)                      # 中央の取り込みも待つ（中央の元DB も写すため）
    assert p02_copy_db.reasons_to_wait([], ["21:30:00 予想を始めます", None], night, journal=False)
    assert p02_copy_db.reasons_to_wait([], done, night, journal=True)


def races_table() -> pd.DataFrame:
    rows = [("2026122844120101", "2026-12-28", base.SOUTH, "7"), ("2026122844120102", "2026-12-28", base.SOUTH, "7"), ("2026122954120412", "2026-12-29", base.KOCHI_FINAL, "7"), ("2026123044120201", "2026-12-30", base.SOUTH, "9")]
    return pd.DataFrame(rows, columns=["race_id", "date", "target", "stage"]).assign(venue=lambda t: t["race_id"].str[8:10], name="", grade="")


def test_元DBが前に写したときのままなら_写し直さない(tmp_path, monkeypatch):
    monkeypatch.setattr(p02_copy_db, "SPARE", 0)
    source, goal = tmp_path / "元.duckdb", tmp_path / "作業" / "写し.duckdb"
    source.write_bytes(b"a" * 10)
    assert p02_copy_db.copy(source, goal) and goal.read_bytes() == b"a" * 10
    assert not p02_copy_db.copy(source, goal)
    source.write_bytes(b"b" * 12)
    assert p02_copy_db.copy(source, goal) and goal.read_bytes() == b"b" * 12
    assert p02_copy_db.minutes_to_wait(["--wait", "90"]) == 90 and p02_copy_db.minutes_to_wait([]) == 0


def pending(paid: set[str]) -> list[str]:
    return p03_extract.pending_days(races_table(), paid, places.START, "2027-01-01")


def test_結果のそろっていない日は結果待ちにし_全部中止の日と_取り込みが先へ進んだあとの抜けは待たない():
    first, second, third = races_table()["race_id"].tolist()[:3]
    assert pending(set()) == ["2026-12-28", "2026-12-29"]                     # 12/30 は全部中止なので、待たない
    assert pending({first}) == ["2026-12-28", "2026-12-29"]                   # 1レースでも結果が無ければ、その日は丸ごと待つ
    assert pending({first, second}) == ["2026-12-29"]
    assert pending({first, second, third}) == []
    assert pending({third}) == []                                             # 結果のある日より前の抜けは、もう入らないものとして待たない


def odds_record(kind: str, announced: str, wins: list[float]) -> bytes:
    """O1 の断面（962 バイト）。単勝だけを入れる。"""
    head = f"O1{kind}20261228" + "20261228" + "44120101"
    body = bytearray(b" " * 962)
    body[:27] = head.ljust(27).encode("ascii")[:27]
    body[27:35] = announced.encode("ascii")
    for at, win in enumerate(wins):
        body[43 + at * 8:43 + at * 8 + 8] = f"{at + 1:02d}{int(win * 10):04d}{at + 1:02d}".encode("ascii")
    body[927:938] = b"00000012345"
    return bytes(body)


def rtd(path: Path, records: list[bytes]) -> None:
    out = b""
    for record in records:
        engine = zlib.compressobj(wbits=-15)
        packed = engine.compress(record) + engine.flush()
        out += b"PK\x03\x04" + b"\x14\x00\x00\x00\x08\x00" + b"\x00" * 8 + len(packed).to_bytes(4, "little") + len(record).to_bytes(4, "little") + b"\x01\x00\x00\x00" + b"a" + packed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)


def test_オッズの一覧は_無いレースと_途中で切れたレースだけ(tmp_path):
    keys = p04_missing_odds.keys_of(races_table(), places.START, "2027-01-01")
    assert keys == ["202612284401", "202612284402", "202612295412"]                          # 中止のレースは入れない
    rtd(tmp_path / "2026" / "0B41202612284401.rtd", [odds_record("1", "12281400", [2.0, 3.0]), odds_record("4", "12281430", [2.1, 2.9])])
    rtd(tmp_path / "2026" / "0B41202612284402.rtd", [odds_record("1", "12281400", [2.0, 3.0])])
    assert p04_missing_odds.missing(keys, tmp_path) == ["202612284402", "202612295412"]
    done = tmp_path / "done.csv"
    done.write_text("0B41,202612295412,0,なし,2026-12-30\n0B41,202612284402,5,ok,2026-12-30\n", encoding="utf-8")
    assert p04_missing_odds.missing(keys, tmp_path, p04_missing_odds.absent(done)) == ["202612284402"]
    p04_missing_odds.forget(["202612284402"], done)
    assert done.read_text(encoding="utf-8").strip() == "0B41,202612295412,0,なし,2026-12-30"


def test_オッズを取りに行くのは_発走から30分たったレースだけ():
    races = races_table().assign(post_time=["1525", "2050", "", "1100"])
    first, end = places.START, "2027-01-01"
    times = p04_missing_odds.settle_times(races, first, end)
    assert times == {"202612284401": datetime(2026, 12, 28, 15, 55), "202612284402": datetime(2026, 12, 28, 21, 20), "202612295412": datetime(2026, 12, 30, 0, 30)}
    assert p04_missing_odds.keys_of(races, first, end, datetime(2026, 12, 28, 15, 54)) == []                       # 1R の発走から 29 分
    assert p04_missing_odds.keys_of(races, first, end, datetime(2026, 12, 28, 15, 55)) == ["202612284401"]
    assert p04_missing_odds.keys_of(races, first, end, datetime(2026, 12, 29, 22, 20)) == ["202612284401", "202612284402"]      # 発走時刻の読めないレースは、次の日から
    assert p04_missing_odds.keys_of(races, first, end, datetime(2026, 12, 30, 0, 30)) == ["202612284401", "202612284402", "202612295412"]


def test_発走の前に取った_なし_は数えない(tmp_path):
    races = races_table().assign(post_time=["1525", "2050", "2040", "1100"])
    times = p04_missing_odds.settle_times(races, places.START, "2027-01-01")
    done = tmp_path / "done.csv"
    done.write_text("0B41,202612284401,0,なし,2026-12-28 01:15:00\n0B41,202612284402,0,なし,2026-12-28 22:20:00\n0B41,202612295412,0,なし\n0B41,209901010101,0,なし,2026-12-28 01:15:00\n", encoding="utf-8")
    assert p04_missing_odds.absent(done) == {"202612284401", "202612284402", "202612295412", "209901010101"}
    # 1つ目は発走の前に取った・3つ目は取った時刻が読めない → もう一度取りに行く。4つ目は対象のレースの表に無いキーなので、記録のまま
    assert p04_missing_odds.absent(done, times) == {"202612284402", "209901010101"}


def test_断片は_元ファイルの断面を1頭1行にしたもの():
    table = p07_fragments.rows_of("202612284401", [odds_record("1", "12281400", [2.0, 3.5]), odds_record("4", "12281430", [2.1, 2.9])])
    assert table[["kubun", "announced", "horse_no", "win"]].values.tolist() == [["1", "12281400", 1, 2.0], ["1", "12281400", 2, 3.5], ["4", "12281430", 1, 2.1], ["4", "12281430", 2, 2.9]]
    assert set(table["win_total"]) == {12345.0} and table["plo"].isna().all()
    assert raw_odds.minute(odds_record("1", "12281400", [2.0])) == 14 * 60


def test_能力の予想は_記録の初日より前の行を変えない():
    old = pd.DataFrame({"race_id": ["2026122744120101", "2026122844120101"], "horse_no": [1, 1], "score": [0.1, 0.2]})
    new = pd.DataFrame({"race_id": ["2026122744120101", "2026122844120101", "2026122944120201"], "horse_no": [1, 1, 1], "score": [0.9, 0.8, 0.7]})
    assert p06_abilities.with_new_days(old, new, places.START)["score"].tolist() == [0.1, 0.8, 0.7]


def made(race: str, target: str, bets, kind=decision.NORMAL, marks=None) -> decision.Decision:
    return decision.Decision(race, target, marks or {1: "◎", 2: "○"}, bets, kind, "A", ["理由"])


def test_判断の無いレースも_作れないとして残し_初日より前は入れない():
    races = {"2026122744120101": "2026-12-27", "2026122844120101": "2026-12-28", "2026122844120102": "2026-12-28"}
    found = record_files.records(races, [made("2026122744120101", base.SOUTH, [("単勝", 1, 0, 0, 100)]), made("2026122844120101", base.SOUTH, [("単勝", 1, 0, 0, 100)])], {})
    assert [(one.race_id, one.kind) for one in found] == [("2026122844120101", decision.NORMAL), ("2026122844120102", FAILED)]
    assert RaceRecord.read(json.loads(json.dumps(found[0].saved()))) == found[0]
    assert found[0].mark_text() == "◎1 ○2"


def test_期待値の線を上げた形は_線だけが変わる():
    plan = decide_banei.raised(strategy.PLAN)
    for ticket, (floor, line, most) in strategy.PLAN.tickets.items():
        assert plan.tickets[ticket] == (floor, pytest.approx(line + 0.10), most)
    assert plan.danger_value == strategy.PLAN.danger_value


def test_荒れやすい交流重賞だけ_4番人気と5番人気の単勝を買う():
    horses = pd.DataFrame({"horse_no": [1, 2, 3, 4, 5, 6], "win": [4.0, 5.0, 6.0, 7.0, 6.5, np.nan]})
    bought = rough_single.decide("r", horses, line=0.30)
    assert bought.bets == [("単勝", 5, 0, 0, 100)] + [("単勝", 4, 0, 0, 100)] and bought.kind == decision.NORMAL
    assert rough_single.decide("r", horses, line=0.90).kind == decision.SKIP


def test_過去のオッズを取る道具は_ある置き場を前から探す(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    (second / "src" / "nvstore" / "recorder").mkdir(parents=True)
    (second / "src" / "nvstore" / "recorder" / "history_fetcher.py").write_text("", encoding="utf-8")
    assert p04_missing_odds.store((first, second)) == second
    with pytest.raises(SystemExit, match="見つかりません"):
        p04_missing_odds.store((first,))
    assert p04_missing_odds.words("23:00")[-2:] == ["--until", "23:00"] and "--until" not in p04_missing_odds.words()


def test_途中の段から続けられる():
    assert run.chosen([]) == run.STEPS
    assert run.chosen(["2026-12-30", "--from", "p05"])[0] == "p05_facts"
    assert all((places.HERE / f"{step}.py").exists() for step in run.STEPS)
    with pytest.raises(SystemExit, match="その段はありません"):
        run.chosen(["--from", "p99"])


def test_終わりの日は_省くと明日で_明日より先と初日より前は渡せない():
    today = date(2026, 12, 30)
    assert run.end_of([], today) == "2026-12-31"
    assert run.end_of(["--wait", "20", "2026-12-30", "--log"], today) == "2026-12-30"          # 待つ分数の 20 を、日付と読み違えない
    for bad in (places.START, "2027-01-01"):
        with pytest.raises(SystemExit, match="渡してください"):
            run.end_of([bad], today)


def test_段に渡す引数は_その段のものだけ():
    words = ["--fetch", "--go", "--wait", "90", "--log"]
    assert run.extra("p04_missing_odds", words) == ["--go", "--fetch"]
    assert run.extra("p02_copy_db", words) == ["--wait", "90"]
    assert run.extra("p05_facts", words) == [] and run.extra("p02_copy_db", []) == []


def test_流した結果は_1行ずつ残る(tmp_path):
    path = tmp_path / "並行記録" / "実行の記録.csv"
    run.note(datetime(2026, 12, 28, 22, 20), "2026-12-29", run.DONE, "", path)
    run.note(datetime(2026, 12, 29, 22, 20), "2026-12-30", run.FAILED, "p05_facts", path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][:4] == ["始めた時刻", "終わりの日の次の日", "結果", "止まった段"]
    assert [row[:4] for row in rows[1:]] == [["2026-12-28 22:20:00", "2026-12-29", "完了", ""], ["2026-12-29 22:20:00", "2026-12-30", "失敗", "p05_facts"]]


def test_同時に2回は流れない(tmp_path):
    first = run.only_one(tmp_path / "実行中.lock")
    assert first is not None and run.only_one(tmp_path / "実行中.lock") is None
    first.close()
    again = run.only_one(tmp_path / "実行中.lock")
    assert again is not None
    again.close()


def test_元DBを写せない日は見送りで_ほかの段が止まったら失敗(monkeypatch):
    codes: dict[str, int] = {}
    monkeypatch.setattr(run.subprocess, "run", lambda command, **_: SimpleNamespace(returncode=codes.get(Path(command[4]).stem, 0)))
    assert run.BUSY_CODE == p02_copy_db.BUSY_CODE
    assert run.run([], "2026-12-30") == (run.DONE, "")
    codes["p02_copy_db"] = run.BUSY_CODE
    assert run.run([], "2026-12-30") == (run.SKIPPED, "p02_copy_db")
    codes.clear()
    codes["p05_facts"] = run.BUSY_CODE                                                       # 写す段のほかで同じ終了コードが出ても、見送りにしない
    assert run.run([], "2026-12-30") == (run.FAILED, "p05_facts")


def test_記録のファイルは_始めた日時の名前(tmp_path):
    with run.log_file(datetime(2026, 12, 28, 22, 20, 5), tmp_path / "logs") as handle:
        handle.write("a")
    assert [path.name for path in (tmp_path / "logs").iterdir()] == ["run-2026-12-28-222005.log"]
