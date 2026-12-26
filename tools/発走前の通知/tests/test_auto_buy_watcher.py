"""AutoBuyWatcher（自動購入の見張りを裏で始める）のテスト。プロセスは起こさない。フォルダは架空。"""

from __future__ import annotations

import json
from pathlib import Path

from 発走前の通知.auto_buy_watcher import AutoBuyWatcher
from 発走前の通知.background_program import BackgroundProgram
from 発走前の通知.notify_settings import SETTINGS_FILE, NotifySettings


class _Program:
    def __init__(self) -> None:
        self.starts: list[tuple[list[str], str, str]] = []

    def start(self, arguments: list[str], label: str, day: str) -> None:
        self.starts.append((arguments, label, day))


def test_開催日を付けて裏で始める() -> None:
    program = _Program()
    AutoBuyWatcher(program).start("2025-04-19")
    assert program.starts == [(["--day", "2025-04-19"], "自動購入の見張り", "2025-04-19")]


def test_設定に道具のフォルダが無ければ作らない(tmp_path: Path) -> None:
    assert AutoBuyWatcher.from_settings(NotifySettings.load(tmp_path, environ={})) is None


def test_設定の道具のフォルダで_既定のプログラムを始める(tmp_path: Path) -> None:
    (tmp_path / SETTINGS_FILE).write_text(json.dumps({"auto_buy_project": "C:/tools/自動投票"}), encoding="utf-8")
    watcher = AutoBuyWatcher.from_settings(NotifySettings.load(tmp_path, environ={}))
    assert watcher is not None
    launched: list[tuple[list[str], Path]] = []

    def popen(command, **options):
        launched.append((list(command), options["cwd"]))
        return object()

    # 作られた裏の処理を、プロセスを起こさない形に組み直して、同じ引数で始める
    made = watcher._program
    assert isinstance(made, BackgroundProgram)
    program = BackgroundProgram(program=made._program, project=made._project, log_folder=tmp_path, log_name=made._log_name,
                                popen=popen, uv="uv", log=lambda _: None)
    AutoBuyWatcher(program).start("2025-04-19")
    folder = Path("C:/tools/自動投票")
    assert launched == [(["uv", "run", "--project", str(folder), "python", "auto_buy.py", "--buy", "--day", "2025-04-19"], folder)]
    assert (tmp_path / "自動購入-2025-04-19.log").is_file()
