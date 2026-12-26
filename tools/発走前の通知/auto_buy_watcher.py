"""自動購入の見張り（このリポジトリの外にある、買い目の出たレースをネット投票で買う道具）を、中央の通知と一緒に裏で始める。"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from 発走前の通知.background_program import BackgroundProgram
from 発走前の通知.notify_settings import NotifySettings

#: 見張りの出力を残す記録のファイル名の頭（``reports/発走前の通知/logs/自動購入-<開催日>.log``）。
AUTO_BUY_LOG_NAME = "自動購入-"
#: 記録と画面に出す名前。
LABEL = "自動購入の見張り"


class Program(Protocol):
    """裏の処理（``BackgroundProgram``）。テストは差し替える。"""

    def start(self, arguments: list[str], label: str, day: str) -> None: ...


class AutoBuyWatcher:
    """``start`` は、見張りの道具のフォルダで、設定の ``auto_buy_program``（既定 ``python auto_buy.py --buy``）に ``--day <開催日>`` を付けて
    裏の処理として始め、すぐ戻る（``uv run --project <auto_buy_project> …``）。見張りは、通知の記録（``reports/発走前の通知/通知の記録/中央/<開催日>/``）に
    買い目の出たレースを見つけるたびに買う。上限の金額・締め切り・二重に買わない決まりは見張りの道具の側が持つ（ここでは何も決めない）。
    見張りは同時に1つしか動かないので、通知を起動し直して2回始めても、2つ目はすぐ終わる。

    例: ``auto_buy_project`` が ``C:/tools/自動投票`` で開催日が 2026-12-27 なら、そのフォルダで
    ``uv run --project C:/tools/自動投票 python auto_buy.py --buy --day 2026-12-27`` を始める。
    """

    def __init__(self, program: Program) -> None:
        self._program = program

    @classmethod
    def from_settings(cls, settings: NotifySettings) -> AutoBuyWatcher | None:
        """設定ファイルに見張りの道具のフォルダ（``auto_buy_project``）があれば作る。無ければ None（自動では買わない）。"""
        if not settings.auto_buy_project:
            return None
        return cls(BackgroundProgram(program=settings.auto_buy_program, project=Path(settings.auto_buy_project),
                                     log_name=AUTO_BUY_LOG_NAME))

    def start(self, day: str) -> None:
        self._program.start(["--day", day], LABEL, day)
