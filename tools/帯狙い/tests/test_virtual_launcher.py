"""ダブルクリック用の virtual.bat と、タスク用の bat・``--task`` の契約のテスト。

cmd.exe は bat をコンソールのコードページで読むので、実行される行に UTF-8 の日本語があると、
行が途中で切れて、コメントの切れ端がコマンドとして実行される。goto で飛び越えた行は解釈されない。
"""

from __future__ import annotations

from argparse import Namespace
from datetime import date
from pathlib import Path

import pytest

from 帯狙い import virtual
from 帯狙い.notice_watch import NoticeWatch

FOLDER = Path(__file__).resolve().parents[1]
BAT = FOLDER / "virtual.bat"
BATS = ["virtual.bat", "virtual_task.bat", "register_virtual_task.bat", "unregister_virtual_task.bat"]


@pytest.mark.parametrize("name", BATS)
def test_bat_is_utf8_without_bom_and_with_crlf(name: str) -> None:
    body = (FOLDER / name).read_bytes()
    body.decode("utf-8")
    assert not body.startswith(b"\xef\xbb\xbf")  # BOM があると、cmd.exe は1行目の @echo off を読めない
    assert body.count(b"\r\n") == body.count(b"\n") > 0


@pytest.mark.parametrize("name", BATS)
def test_bat_has_japanese_only_in_the_skipped_comment(name: str) -> None:
    lines = (FOLDER / name).read_bytes().split(b"\r\n")
    assert lines[:2] == [b"@echo off", b"goto :main"]
    label_at = lines.index(b":main")
    assert [line for line in lines[:2] + lines[label_at:] if not line.isascii()] == []


def test_bat_runs_the_virtual_tool_and_opens_the_page() -> None:
    text = BAT.read_bytes().decode("utf-8")
    assert "python virtual.py --open %*" in text


def test_task_bat_runs_the_task_mode_without_waiting_for_a_key() -> None:
    text = (FOLDER / "virtual_task.bat").read_bytes().decode("utf-8")
    assert "python virtual.py --task" in text
    assert "pause" not in text.split(":main", 2)[2]


def test_中央の通知が動いているかは_localの付かないnotifyだけを見る() -> None:
    local_only = ['"python.exe" notify.py --local', "python.exe -m nvstore.cli record-odds"]
    assert not NoticeWatch(lambda: local_only).jra_running()
    assert NoticeWatch(lambda: [*local_only, '"python.exe" notify.py']).jra_running()


def test_taskは今日までの14日で_保存してある予想のある日だけを記録する(tmp_path: Path) -> None:
    for name in ("2026-12-27", "2027-01-05", "2027-01-17", "2027-01-24", "2027-01-25", "まとめ"):
        (tmp_path / name).mkdir()
    args = Namespace(task=True, date=None, date_from=None, date_to=None)
    assert virtual.days(tmp_path, args, date(2027, 1, 24)) == [date(2027, 1, 17), date(2027, 1, 24)]
    assert virtual.days(tmp_path, args, date(2027, 1, 5)) == [date(2027, 1, 5)]  # 仮想運用の最初の日より前は記録しない
    assert virtual.days(tmp_path, Namespace(task=False, date=None, date_from=None, date_to=None), date(2027, 1, 5)) == [date(2027, 1, 5)]


def test_taskは中央の通知が動いていれば元DBを開かずに終わり_進み具合を残す(tmp_path: Path) -> None:
    args = Namespace(task=True, out_dir=tmp_path / "仮想運用", db=tmp_path / "無い.duckdb", report_only=False)
    virtual._run_task(args, NoticeWatch(lambda: ["python.exe notify.py"]))  # noqa: SLF001
    logs = list((tmp_path / "仮想運用" / virtual.TASK_LOGS).glob("task-*.log"))
    assert len(logs) == 1
    assert "何もせずに終わります" in logs[0].read_text(encoding="utf-8")
