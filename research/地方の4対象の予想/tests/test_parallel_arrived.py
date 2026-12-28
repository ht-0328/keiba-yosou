"""並行記録の「届いた分」の版（買う時刻に、実際に手元に届いていた発表で決める版）を確かめる（合成データだけ）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import arrived  # noqa: E402
import arrived_decide  # noqa: E402
import arrived_find  # noqa: E402
import arrived_mode  # noqa: E402
import arrived_odds  # noqa: E402
import base  # noqa: E402
import decision  # noqa: E402
import p10_ledger  # noqa: E402
import p11_report  # noqa: E402
import places  # noqa: E402
import record_files  # noqa: E402
import run  # noqa: E402
from pool_slip import OddsSlip  # noqa: E402
from race_record import FAILED  # noqa: E402

DAY, RACE, OTHER = "2026-12-28", "2026122844140301", "2026122844140302"
POST = 15 * 60 + 25          # 15:25 発走


def record(kind: str, stamp: str, mark: bytes = b"") -> bytes:
    """時系列の断面のまね（種別 O1・データ区分・開催日・発表の月日時分だけを入れたもの）。"""
    body = bytearray(b" " * 40)
    body[0:2], body[2:3], body[11:19], body[27:35] = b"O1", kind.encode(), b"20261228", stamp.encode()
    return bytes(body) + mark


def slip(stamp: str, taken: str, kind: str = "1") -> OddsSlip:
    at = int(stamp[4:6]) * 60 + int(stamp[6:8])
    return OddsSlip(record(kind, stamp), at, datetime.fromisoformat(f"{DAY} {taken}"), Path("x.gz"))


def notice(folder: Path, stamp: str | None) -> None:
    (folder / "地方" / DAY).mkdir(parents=True, exist_ok=True)
    (folder / "地方" / DAY / f"{RACE}.直前.json").write_text(json.dumps({arrived.KEY: stamp} if stamp else {}), encoding="utf-8")


def test_発表の月日時分を_開催日の0時からの分にする():
    assert arrived.minute_of("12281508", DAY) == 15 * 60 + 8
    assert arrived.minute_of("12272230", DAY) == -90
    assert arrived.minute_of("12312350", "2027-01-01") == -10
    assert arrived.minute_of("", DAY) is None and arrived.minute_of(None, DAY) is None and arrived.minute_of("1228150", DAY) is None


def test_10分前は_通知の記録の発表を使う(tmp_path):
    notice(tmp_path, "12281504")
    found = arrived.find(RACE, DAY, POST, 10, [slip("12281508", "15:14:50")], tmp_path)
    assert (found.source, found.at) == (arrived.NOTICE, 15 * 60 + 4)


def test_8分前は_通知の記録とオッズの記録の新しいほうを使う(tmp_path):
    notice(tmp_path, "12281504")
    newer = arrived.find(RACE, DAY, POST, 8, [slip("12281508", "15:16:40")], tmp_path)
    assert (newer.source, newer.at) == (arrived.SHELF, 15 * 60 + 8)
    older = arrived.find(RACE, DAY, POST, 8, [slip("12281459", "15:14:00")], tmp_path)
    assert (older.source, older.at) == (arrived.NOTICE, 15 * 60 + 4)


def test_通知の記録が無ければ_買う時刻の60秒あとまでに取った分のうち_いちばん新しい発表(tmp_path):
    slips = [slip("12281459", "15:10:00"), slip("12281504", "15:15:50"), slip("12281508", "15:16:10"), slip("12281510", "15:14:00", kind="4")]
    found = arrived.find(RACE, DAY, POST, 10, slips, tmp_path)
    assert (found.source, found.at, found.taken) == (arrived.SHELF, 15 * 60 + 4, datetime.fromisoformat(f"{DAY} 15:15:50"))
    assert arrived.find(RACE, DAY, POST, 10, slips[2:], tmp_path) == arrived.Arrival(arrived.UNKNOWN)
    notice(tmp_path, None)
    assert arrived.find(RACE, DAY, POST, 10, [], tmp_path).source == arrived.UNKNOWN


def test_時系列から_その発表の断面を取る_無ければその前でいちばん新しい発表():
    records = [record("1", "12281459", b"a"), record("1", "12281504", b"b"), record("1", "12281504", b"c"), record("1", "12281509", b"d"), record("4", "12281503", b"e")]
    assert arrived.record_at(records, 15 * 60 + 4) == (records[2], 15 * 60 + 4)
    assert arrived.record_at(records, 15 * 60 + 8) == (records[2], 15 * 60 + 4)
    assert arrived.record_at(records, 14 * 60) is None


def test_付表の行は_発走の何分前の発表かと_決めた方式と同じ発表かを残す():
    race, now = SimpleNamespace(date=DAY, target=base.SOUTH, race_id=RACE, post_time="1525"), datetime(2026, 12, 28, 22, 30)
    row = dict(zip(arrived.SHEET_COLUMNS, arrived_find.sheet_row(race, 10, arrived.Arrival(arrived.NOTICE, POST - 21), 16.0, now)))
    assert (row["発走の何分前の発表か"], row["買う時刻より何分前か"], row["決めた方式と同じ発表か"], row["発表の時刻"]) == (21, 11, "違う", "15:04")
    same = dict(zip(arrived.SHEET_COLUMNS, arrived_find.sheet_row(race, 8, arrived.Arrival(arrived.SHELF, POST - 16, now), 16.0, now)))
    assert (same["決めた方式と同じ発表か"], same["取った時刻"]) == ("同じ", "22:30:00")
    lost = dict(zip(arrived.SHEET_COLUMNS, arrived_find.sheet_row(race, 10, arrived.Arrival(arrived.UNKNOWN), float("nan"), now)))
    assert (lost["出どころ"], lost["発表（0時からの分）"], lost["決めた方式と同じ発表か"]) == (arrived.UNKNOWN, "", "")


def test_これから判断するのは_付表にあって台帳にまだ無いレース():
    sheet = pd.DataFrame([(DAY, RACE, 10), (DAY, RACE, 8), ("2026-12-29", OTHER, 10), ("2026-12-30", "x", 10)], columns=["開催日", "race_id", "分前"])
    book = pd.DataFrame([(arrived.METHOD, RACE, 10), (places.MAIN_METHOD, RACE, 8)], columns=["方式", "race_id", "分前"])
    found = arrived_find.fresh(sheet, book, {"2026-12-29"}, "2026-12-30")
    assert list(zip(found["race_id"], found["分前"])) == [(RACE, 8)]


def test_判断に使う表は_届いていた発表の断面と_分からない理由を持つ():
    records = [record("1", "12281459", b"a"), record("1", "12281504", b"b")]
    row = {"race_id": RACE, "対象": base.SOUTH, "開催日": DAY, "分前": 10.0, "発表（0時からの分）": float(POST - 20), "発走の何分前の発表か": 20.0, "出どころ": arrived.NOTICE}
    found = dict(zip(arrived_find.TABLE_COLUMNS, arrived_find.snapshot_row(row, records)))
    assert (found["known"], found["model"], found["at"], found["minutes_before"], found["raw"]) == (True, 14, POST - 21, 21, records[1])
    assert arrived_find.snapshot_row(row, [])[6] == arrived_find.NO_SOURCE
    assert arrived_find.snapshot_row(row | {"発表（0時からの分）": float("nan")}, records)[6] == arrived_find.NOT_FOUND


def original(spec: str, target: str, period: str, which: str) -> pd.DataFrame:
    """元の読み方のまね: 3レースの断面（K14 は発走 16 分前、K30 は 31 分前の発表）。"""
    before = {"K14": 16, "K30": 31, "final": -1}[which]
    return pd.DataFrame({"race_id": ["a", "b", "c"], "which": which, "minutes_before": before, "raw": [b"a", b"b", b"c"]})


def swapped(monkeypatch, rows: pd.DataFrame, spec: str, which: str) -> pd.DataFrame:
    monkeypatch.setattr(arrived_odds.odds, "races", lambda target, period: pd.DataFrame({"race_id": ["a", "b", "c", "d"]}))
    return arrived_odds.ArrivedOdds(original, rows, 14, 10)(spec, base.SOUTH, "最後", which).set_index("race_id")


def test_形の分の断面だけを_届いていた発表のものに差し替える(monkeypatch):
    rows = pd.DataFrame({"race_id": ["b", "c", "d", "z"], "known": [True, False, True, True], "minutes_before": [21.0, None, 13.0, 20.0], "raw": [b"B", None, b"D", b"Z"]})
    found = swapped(monkeypatch, rows, "0B41", "K14")
    assert list(found.index) == ["a", "b", "d"]                       # c は分からないので無くす。d は元に無くても足す。z はこの対象・期間のレースでない
    assert found.loc["a", ["minutes_before", "raw"]].tolist() == [16, b"a"]
    assert found.loc["b", ["minutes_before", "raw"]].tolist() == [25, b"B"]          # 発走 21 分前の発表 + （14 − 10）。age = 25 − 14 = 買う時刻より 11 分前
    assert found.loc["d", ["minutes_before", "raw", "which"]].tolist() == [17, b"D", "K14"]


def test_ほかの分の断面は_届いていた発表より新しいときだけ差し替える(monkeypatch):
    rows = pd.DataFrame({"race_id": ["a", "b", "c"], "known": [True, True, False], "minutes_before": [40.0, 21.0, None], "raw": [b"A", b"B", None]})
    found = swapped(monkeypatch, rows, "0B41", "K30")
    assert list(found.index) == ["a", "b"]
    assert found.loc["a", ["minutes_before", "raw"]].tolist() == [40, b"A"]          # 31 分前の発表は、届いていた 40 分前の発表より新しい
    assert found.loc["b", ["minutes_before", "raw"]].tolist() == [31, b"b"]
    assert swapped(monkeypatch, rows, "0B41", "final")["raw"].tolist() == [b"a", b"b", b"c"]


def test_馬連の時系列は_決めたレースの分を落とし_確定は元のまま返す(monkeypatch):
    rows = pd.DataFrame({"race_id": ["a", "c"], "known": [True, False], "minutes_before": [21.0, None], "raw": [b"A", None]})
    assert swapped(monkeypatch, rows, "0B42", "K14")["raw"].tolist() == [b"b"]          # 届いていた馬連の発表は調べていないので、決めたレース（a・c）では使わない
    assert swapped(monkeypatch, rows, "0B42", "final")["raw"].tolist() == [b"a", b"b", b"c"]


def bet(race: str, kind: str = decision.NORMAL) -> decision.Decision:
    return decision.Decision(race, base.SOUTH, {1: "◎"}, [("単勝", 1, 0, 0, 100)] if kind == decision.NORMAL else [], kind, "A", ["理由"])


def mode_of(tmp_path) -> arrived_mode.ArrivedMode:
    rows = [("a", base.SOUTH, DAY, 10, 14, True, "", 900, 21, b"A"), ("b", base.SOUTH, DAY, 10, 14, False, arrived_find.NOT_FOUND, None, None, None),
            ("c", base.SOUTH, DAY, 8, 12, True, "", 900, 21, b"C"), ("d", base.BANEI, DAY, 10, 14, True, "", 900, 21, b"D"), ("e", base.SOUTH, "2027-01-02", 10, 14, True, "", 900, 21, b"E")]
    pd.DataFrame(rows, columns=arrived_find.TABLE_COLUMNS).to_parquet(tmp_path / "t.parquet", index=False)
    return arrived_mode.ArrivedMode.read(["--arrived", "10", "--month", "2026-12"], base.SOUTH, tmp_path / "t.parquet")


def test_届いた分の版の段取りは_その対象と買う時刻と月のレースだけを持つ(tmp_path):
    mode = mode_of(tmp_path)
    assert (mode.buy, mode.model, mode.month, list(mode.rows["race_id"])) == (10, 14, "2026-12", ["a", "b"])
    assert mode.south_arrivals() == {"a": (900, 10)} and mode.unknown() == {"b": arrived_find.NOT_FOUND}
    assert arrived_mode.ArrivedMode.read(["2026-12-29"], base.SOUTH, tmp_path / "t.parquet") is None


def test_届いた分の版は_名前と分前を替えて_判断するレースの分だけを書く(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(record_files, "save", lambda *words, **named: saved.append((words, named)))
    mode = mode_of(tmp_path)
    mode.save(places.MAIN_METHOD, [bet("a"), bet("b"), bet("old")], {"old": "x"})
    (method, target, minutes, kept, reasons), named = saved[0]
    assert (method, target, minutes, named) == ("決めた方式（届いた分）", base.SOUTH, 10, {"only": {"a", "b"}})
    assert [one.race_id for one in kept] == ["a"] and reasons == {"b": arrived_find.NOT_FOUND}


def test_判断のファイルに_ほかのレースの記録を残して足せる(tmp_path, monkeypatch):
    races = pd.DataFrame({"race_id": ["a", "b", "c"], "date": [DAY, DAY, "2027-01-02"], "stage": ["7", "7", "7"]})
    monkeypatch.setattr(record_files.odds, "races", lambda target, period: races)
    monkeypatch.setattr(record_files, "path_of", lambda method, target, minutes: tmp_path / f"{method}-{target}-K{minutes}.json")
    record_files.save(arrived.METHOD, base.SOUTH, 10, [bet("a")], {"b": "理由1"}, only={"a", "b"})
    record_files.save(arrived.METHOD, base.SOUTH, 10, [bet("c", decision.SKIP)], {}, only={"c"})
    found = json.loads((tmp_path / f"{arrived.METHOD}-{base.SOUTH}-K10.json").read_text(encoding="utf-8"))
    assert [(one["race_id"], one["kind"]) for one in found] == [("a", decision.NORMAL), ("b", FAILED), ("c", decision.SKIP)]


def test_届いた分の版は記録の初日から_候補の届いた分の版は元の候補と同じ日から():
    before = pd.DataFrame({"方式": [places.MAIN_METHOD], "対象": [base.SOUTH], "開催日": ["2026-12-30"]})
    saved = {}
    assert p10_ledger.first_day(arrived.METHOD, base.SOUTH, before, saved) == places.START
    assert p10_ledger.first_day("案A（届いた分）", base.SOUTH, before, saved) == "2026-12-31"
    assert saved == {f"案A|{base.SOUTH}": "2026-12-31"}


def test_対象と買う時刻と月ごとに_月の古い順で流す():
    table = pd.DataFrame({"target": [base.SOUTH, base.BANEI, base.SOUTH, base.SOUTH], "buy": [8, 10, 10, 10], "date": ["2027-01-02", "2026-12-30", "2026-12-30", "2026-12-31"]})
    assert arrived_decide.groups(table) == [(base.BANEI, 10, "2026-12"), (base.SOUTH, 10, "2026-12"), (base.SOUTH, 8, "2027-01")]


def ledger_rows() -> pd.DataFrame:
    rows = [(places.MAIN_METHOD, 14, "a", decision.NORMAL, "単勝", 1, 100, ""), (places.MAIN_METHOD, 14, "b", decision.NORMAL, "単勝", 2, 100, ""), (places.MAIN_METHOD, 14, "c", decision.SKIP, "", 0, 0, ""),
            (places.MAIN_METHOD, 14, "d", decision.NORMAL, "単勝", 4, 100, ""), (arrived.METHOD, 10, "a", decision.NORMAL, "単勝", 1, 100, ""), (arrived.METHOD, 10, "b", decision.SKIP, "", 0, 0, ""),
            (arrived.METHOD, 10, "c", FAILED, "", 0, 0, arrived_find.NOT_FOUND), (places.MAIN_METHOD, 12, "a", decision.NORMAL, "単勝", 1, 100, "")]
    return pd.DataFrame(rows, columns=["方式", "分前", "race_id", "種類", "券種", "a", "金額", "理由"]).assign(対象=base.SOUTH, b=0, c=0)


def test_成績の表は_決めた方式と届いた分の版の買い目の同じと違うを数える():
    sheet = pd.DataFrame({"race_id": ["a", "b", "c", "a"], "分前": [10, 10, 10, 8], "決めた方式と同じ発表か": ["同じ", "違う", "", "同じ"], "買う時刻より何分前か": [6, 21, float("nan"), 4],
                          "決めた方式の断面は発走の何分前か": [16, 16, 16, 12], "発走の何分前の発表か": [16, 31, float("nan"), 12]})
    found = p11_report.arrived_counts(ledger_rows(), sheet)
    assert found == [[base.SOUTH, "14分前までの発表 → 10分前に届いていた分", 3, 1, 1, 1, 1, 1, "16・16", "24・30"]]
    assert p11_report.arrived_text(ledger_rows().query("方式 == @places.MAIN_METHOD"), pd.DataFrame(), None, sheet) == []


def test_方式の並びは_決めた方式_届いた分の版_今の方式_候補の順():
    keys = [("案A", 14), (places.CURRENT_METHOD, 10), (arrived.METHOD, 8), (places.MAIN_METHOD, 12), (arrived.METHOD, 10), (places.MAIN_METHOD, 14)]
    assert sorted(keys, key=p11_report.order) == [(places.MAIN_METHOD, 14), (places.MAIN_METHOD, 12), (arrived.METHOD, 10), (arrived.METHOD, 8), (places.CURRENT_METHOD, 10), ("案A", 14)]


def fake_run(codes: dict[str, int], seen: list):
    def runner(command, **named):
        seen.append((Path(command[4]).stem, named.get("env", {}).get("LOCAL4_PARALLEL")))
        return SimpleNamespace(returncode=codes.get(Path(command[4]).stem, 0))

    return runner


def test_届いた分の版の段が失敗しても_飛ばして台帳と成績まで進む(monkeypatch):
    seen = []
    monkeypatch.setattr(run.subprocess, "run", fake_run({"arrived_decide": 1}, seen))
    assert run.run(["--from", "decide_south"], "2026-12-29") == (run.DONE, "arrived_decide（飛ばした）")
    assert [name for name, _ in seen] == ["decide_south", "arrived_find", "arrived_decide", "decide_current", "p09_compare", "p10_ledger", "p11_report"]
    monkeypatch.setattr(run.subprocess, "run", fake_run({"decide_south": 1}, seen))
    assert run.run(["--from", "decide_south"], "2026-12-29") == (run.FAILED, "decide_south")


def test_あとの段は_並行記録の環境変数を渡さずに流し_失敗した段の名前を返す(monkeypatch):
    seen = []
    monkeypatch.setenv("LOCAL4_PARALLEL", "2026-12-29")
    monkeypatch.setattr(run.subprocess, "run", fake_run({"c19_live_vs_estimate": 2}, seen))
    assert run.after() == ["c19_live_vs_estimate"]
    assert seen == [("c18_record_coverage", None), ("c19_live_vs_estimate", None), ("c20_ledger_odds", None)]
    assert run.after(None, run.UNLOCKED) == [] and seen[3:] == [("n32_later", None)]
    assert all((places.HERE.parent / f"{step}.py").exists() for step in (*run.AFTER, *run.UNLOCKED))


def test_あとの段が失敗しても_並行記録の結果は完了のままで_失敗を1行残す(monkeypatch, tmp_path):
    noted = []
    monkeypatch.setattr(run, "note", lambda started, end, outcome, step: noted.append((outcome, step)))
    monkeypatch.setattr(run, "only_one", lambda path: (tmp_path / "鍵").open("a+b"))
    monkeypatch.setattr(run, "run", lambda words, end, out: (run.DONE, ""))
    monkeypatch.setattr(run, "after", lambda out, steps=run.AFTER: ["c19_live_vs_estimate"] if steps == run.AFTER else ["n32_later"])
    monkeypatch.setattr(run.base, "PARALLEL_END", None)
    monkeypatch.setattr(sys, "argv", ["run.py", "--after"])
    try:
        run.main()
    except SystemExit as stopped:
        assert stopped.code == 0                                                             # 終了コードは、並行記録が完了したときのまま
    assert noted == [(run.DONE, ""), (run.AFTER_FAILED, "c19_live_vs_estimate・n32_later")]
    noted.clear()
    monkeypatch.setattr(sys, "argv", ["run.py"])                                             # --after を付けなければ、あとの段は流さない
    monkeypatch.setattr(run, "after", lambda out, steps=run.AFTER: noted.append("流した") or [])
    try:
        run.main()
    except SystemExit:
        pass
    assert noted == [(run.DONE, "")]


def test_鍵を返してから流す段は_並行記録の鍵が空いてから始まる(monkeypatch, tmp_path):
    held = []

    def stage(out, steps=run.AFTER):
        lock = run.only_one(run.LOCK)                                                        # 同じ鍵を取れるかで、その時点で run.py が鍵を持っているかが分かる
        held.append((steps, lock is None))
        if lock:
            lock.close()
        return []

    monkeypatch.setattr(run, "LOCK", tmp_path / "鍵")
    monkeypatch.setattr(run, "note", lambda started, end, outcome, step: None)
    monkeypatch.setattr(run, "run", lambda words, end, out: (run.DONE, ""))
    monkeypatch.setattr(run, "after", stage)
    monkeypatch.setattr(run.base, "PARALLEL_END", None)
    monkeypatch.setattr(sys, "argv", ["run.py", "--after"])
    try:
        run.main()
    except SystemExit:
        pass
    assert held == [(run.AFTER, True), (run.UNLOCKED, False)]
