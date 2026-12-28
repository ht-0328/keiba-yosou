"""地方の4対象の予想を通知に差し込む部品（Local4Store・Local4Runner・Local4Message・Local4SavedAt・Local4DayResults）のテスト。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from 発走前の通知.local4_day_results import FAILED_TEXT, Local4DayResults
from 発走前の通知.local4_message import FAILED_NOTE, Local4Message
from 発走前の通知.local4_runner import PREPARE_GRACE, PREPARE_SECONDS, Local4Runner
from 発走前の通知.local4_saved_at import Local4SavedAt
from 発走前の通知.local4_store import Local4Store
from 発走前の通知.race_notice import RaceNotice

_DAY = "2026-12-29"
_SOUTH = "2026122944140401"
_OTHER = "2026122936151001"


class _Inner:
    """これまでの予想・文・保存先・成績のどれにもなる、呼ばれたことを覚えるだけの部品。"""

    def __init__(self, fail: bool = False, days: tuple[str, ...] = ()) -> None:
        self.calls: list[str] = []
        self._fail = fail
        self._days = days

    def run_day(self, day: str, until: datetime | None = None) -> None:
        self.calls.append(f"day {day}")
        if self._fail:
            raise RuntimeError("これまでの朝の準備の失敗")

    def run_race(self, rid: str, day: str) -> None:
        self.calls.append(rid)
        if self._fail:
            raise RuntimeError("これまでの予想の失敗")

    def log_path(self, day: str) -> Path:
        return Path("記録")

    def build(self, key: str) -> RaceNotice:
        if self._fail:
            raise LookupError("これまでの成績なし")
        return RaceNotice(text=f"これまで {key}", attachments=(Path("前.md"),))

    def saved_at(self, rid: str) -> datetime | None:
        return datetime(2026, 12, 28, 10, 40)

    def days(self, since: str, before: str) -> list[str]:
        return list(self._days)

    def waiting(self, day: str) -> int:
        return 1


class _Process:
    """別プロセスの代わり。``write`` があれば、--out の場所にそれを書く。``error`` があれば、それを投げる。"""

    def __init__(self, write: dict | None = None, error: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self._write = write
        self._error = error

    def run(self, arguments: list[str], label: str, day: str) -> None:
        self.calls.append(arguments)
        if self._error:
            raise self._error
        if self._write is not None:
            Path(arguments[arguments.index("--out") + 1]).write_text(json.dumps(self._write, ensure_ascii=False), encoding="utf-8")


def _save(store: Local4Store, rid: str, record: dict) -> None:
    store.path(rid).parent.mkdir(parents=True, exist_ok=True)
    store.path(rid).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def test_記録の置き場と_通知できるかの見分け(tmp_path: Path) -> None:
    store = Local4Store(tmp_path)
    assert store.path(_SOUTH) == tmp_path / _DAY / f"{_SOUTH}.json"
    assert store.load(_SOUTH) is None and not store.ready(_SOUTH) and store.saved_at(_SOUTH) is None
    _save(store, _SOUTH, {"対象": "南関東", "文": "南関東の文"})
    _save(store, _OTHER, {"対象": "対象外"})
    assert store.ready(_SOUTH) and not store.ready(_OTHER)
    assert store.days("2026-12-01", "2026-12-30") == [_DAY] and store.days("2026-12-30", "2026-12-31") == []
    _save(store, _SOUTH, {"対象": "南関東", "失敗": "ValueError: 何か"})
    assert not store.ready(_SOUTH)
    store.clear(_SOUTH)
    assert store.load(_SOUTH) is None


def test_発走前は_これまでの予想と4対象の判断の両方を動かす(tmp_path: Path) -> None:
    store, inner = Local4Store(tmp_path), _Inner()
    decide = _Process(write={"対象": "南関東", "文": "南関東の文"})
    _save(store, _SOUTH, {"対象": "南関東", "文": "古い文"})
    Local4Runner(inner, store=store, decide=decide, prepare=_Process(), log=lambda text: None).run_race(_SOUTH, _DAY)
    assert inner.calls == [_SOUTH]
    assert decide.calls == [[_SOUTH, "--out", str(store.path(_SOUTH))]]
    assert store.load(_SOUTH)["文"] == "南関東の文"


def test_4対象の判断が失敗しても_これまでの予想は終わる_古い記録は残さない(tmp_path: Path) -> None:
    store, inner, said = Local4Store(tmp_path), _Inner(), []
    _save(store, _SOUTH, {"対象": "南関東", "文": "古い文"})
    runner = Local4Runner(inner, store=store, decide=_Process(error=subprocess.TimeoutExpired("decide", 180)), prepare=_Process(), log=said.append)
    runner.run_race(_SOUTH, _DAY)
    assert inner.calls == [_SOUTH] and store.load(_SOUTH) is None
    assert "4対象の予想を作れませんでした" in said[0]


def test_これまでの予想だけが失敗したら_4対象の判断があれば続ける(tmp_path: Path) -> None:
    store = Local4Store(tmp_path)
    ready = Local4Runner(_Inner(fail=True), store=store, decide=_Process(write={"対象": "南関東", "文": "南関東の文"}), prepare=_Process(), log=lambda text: None)
    ready.run_race(_SOUTH, _DAY)
    other = Local4Runner(_Inner(fail=True), store=store, decide=_Process(write={"対象": "対象外"}), prepare=_Process(), log=lambda text: None)
    with pytest.raises(RuntimeError, match="これまでの予想の失敗"):
        other.run_race(_OTHER, _DAY)


def test_朝は_これまでの準備のあとに4対象の準備_失敗は知らせる(tmp_path: Path) -> None:
    inner, prepare = _Inner(), _Process()
    until = datetime(2026, 12, 29, 10, 36)
    Local4Runner(inner, store=Local4Store(tmp_path), decide=_Process(), prepare=prepare, log=lambda text: None).run_day(_DAY, until)
    assert inner.calls == [f"day {_DAY}"] and prepare.calls == [["--day", _DAY, "--until", "2026-12-29T10:36"]]
    broken = Local4Runner(_Inner(), store=Local4Store(tmp_path), decide=_Process(), prepare=_Process(error=RuntimeError("段の失敗")), log=lambda text: None)
    with pytest.raises(RuntimeError, match="4対象の朝の準備ができませんでした"):
        broken.run_day(_DAY)
    after_failure = _Process()
    with pytest.raises(RuntimeError, match="これまでの朝の準備の失敗"):
        Local4Runner(_Inner(fail=True), store=Local4Store(tmp_path), decide=_Process(), prepare=after_failure, log=lambda text: None).run_day(_DAY)
    assert after_failure.calls == [["--day", _DAY]]                              # これまでの準備が失敗しても、4対象の準備は動かす


def test_朝の準備を待つ長さは_打ち切りの時刻の少しあとまで(tmp_path: Path) -> None:
    runner = Local4Runner(_Inner(), store=Local4Store(tmp_path), log=lambda text: None, now=lambda: datetime(2026, 12, 29, 8, 40))
    assert runner.prepare_seconds(None) == PREPARE_SECONDS
    assert runner.prepare_seconds(datetime(2026, 12, 29, 9, 0)) == 20 * 60 + PREPARE_GRACE
    assert runner.prepare_seconds(datetime(2026, 12, 29, 12, 0)) == PREPARE_SECONDS    # 上限
    assert runner.prepare_seconds(datetime(2026, 12, 29, 8, 30)) == PREPARE_GRACE      # 過ぎていても、少しは待つ


def test_前の記録を消せなくても_予想は続ける(tmp_path: Path) -> None:
    class _Locked(Local4Store):
        def clear(self, rid: str) -> None:
            raise PermissionError("使用中")

    inner, said = _Inner(), []
    Local4Runner(inner, store=_Locked(tmp_path), decide=_Process(write={"対象": "対象外"}), prepare=_Process(), log=said.append).run_race(_OTHER, _DAY)
    assert inner.calls == [_OTHER] and "消せませんでした" in said[0]


def test_文は_4対象のレースだけ差し替える(tmp_path: Path) -> None:
    store = Local4Store(tmp_path)
    message = Local4Message(_Inner(), store)
    assert message.build(_SOUTH).text == f"これまで {_SOUTH}"                       # 記録が無ければ、これまでの文
    _save(store, _SOUTH, {"対象": "南関東", "文": "南関東の文"})
    _save(store, _OTHER, {"対象": "対象外"})
    notice = message.build(_SOUTH)
    assert notice.text == "南関東の文" and notice.attachments == ()                # これまでの文と画像は出さない
    assert message.build(_OTHER).text == f"これまで {_OTHER}"
    _save(store, _SOUTH, {"対象": "南関東", "失敗": "ValueError: 何か"})
    failed = message.build(_SOUTH)
    assert failed.text == f"これまで {_SOUTH}\n{FAILED_NOTE}" and failed.attachments == (Path("前.md"),)
    _save(store, _SOUTH, {"対象": "南関東", "失敗": "判断の途中で止まった（時間切れ）"})   # 時間切れで止めたレースに残る書きかけ
    assert message.build(_SOUTH).text.endswith(FAILED_NOTE)
    _save(store, _OTHER, {"対象": "不明", "失敗": "IOException: 元DB を開けない"})          # 4対象かどうか分からないレースには、注意書きを付けない
    assert message.build(_OTHER).text == f"これまで {_OTHER}"


def test_作られた時刻は_新しい方(tmp_path: Path) -> None:
    store = Local4Store(tmp_path)
    saved = Local4SavedAt(_Inner(), store)
    assert saved.saved_at(_SOUTH) == datetime(2026, 12, 28, 10, 40)
    _save(store, _SOUTH, {"対象": "南関東", "文": "南関東の文"})
    assert saved.saved_at(_SOUTH) == store.saved_at(_SOUTH) > datetime(2026, 12, 28, 10, 40)


def test_成績は_これまでの分と4対象の分を1つにまとめる(tmp_path: Path) -> None:
    store = Local4Store(tmp_path / "記録")
    _save(store, _SOUTH, {"対象": "南関東", "文": "南関東の文"})
    table = tmp_path / "成績.md"
    table.write_text("表", encoding="utf-8")
    process = _Process(write={"結果待ち": 2, "文": "4対象の成績", "添付": str(table)})
    results = Local4DayResults(_Inner(days=("2026-12-27",)), store=store, process=process, folder=tmp_path / "成績", log=lambda text: None)
    (tmp_path / "成績").mkdir()
    assert results.days("2026-12-01", "2026-12-30") == ["2026-12-27", _DAY]
    assert results.waiting(_DAY) == 3
    notice = results.build(_DAY)
    assert notice.text == f"これまで {_DAY}\n\n4対象の成績" and notice.attachments == (Path("前.md"), table)
    assert process.calls[-1] == ["--day", _DAY, "--out", str(tmp_path / "成績" / f"{_DAY}.json")]


def test_成績は_片方が出せなくても_もう片方を出す(tmp_path: Path) -> None:
    store = Local4Store(tmp_path / "記録")
    _save(store, _SOUTH, {"対象": "南関東", "文": "南関東の文"})
    (tmp_path / "成績").mkdir()
    only_new = Local4DayResults(_Inner(fail=True), store=store, process=_Process(write={"結果待ち": 0, "文": "4対象の成績", "添付": None}), folder=tmp_path / "成績", log=lambda text: None)
    assert only_new.build(_DAY).text == "4対象の成績"
    only_old = Local4DayResults(_Inner(), store=store, process=_Process(error=RuntimeError("数えられない")), folder=tmp_path / "成績", log=lambda text: None)
    assert only_old.build(_DAY).text == f"これまで {_DAY}\n\n{FAILED_TEXT}" and only_old.waiting(_DAY) == 1   # 数えられなかったことを書く
    no_local4 = Local4DayResults(_Inner(), store=Local4Store(tmp_path / "空"), process=_Process(), folder=tmp_path / "成績", log=lambda text: None)
    assert no_local4.build(_DAY).text == f"これまで {_DAY}"                       # 4対象の通知の無い日は、これまでの成績だけ
    nothing = Local4DayResults(_Inner(fail=True), store=Local4Store(tmp_path / "空"), process=_Process(), folder=tmp_path / "成績", log=lambda text: None)
    with pytest.raises(LookupError):
        nothing.build(_DAY)
