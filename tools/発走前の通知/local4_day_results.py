"""地方のその日の成績に、4対象（ばんえい・交流重賞・高知ファイナル・南関東）の通知した買い目の成績を足す。"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from 発走前の通知.day_notifier_protocols import DayResults
from 発走前の通知.folders import LOCAL4_FOLDER, LOCAL4_LOG_NAME, LOCAL4_RESULTS_SCRIPT
from 発走前の通知.forecast_runner import ForecastRunner
from 発走前の通知.local4_store import Local4Store
from 発走前の通知.process_tree_run import ProcessTreeRun
from 発走前の通知.race_notice import RaceNotice

#: 成績を数えるのを待つ長さの上限（秒）。
RESULTS_SECONDS = 600
#: 成績の記録の項目の名前（書くのは研究「地方の4対象の予想」の analysis/live/results.py）。
WAITING, TEXT, ATTACHMENT = "結果待ち", "文", "添付"
_FAILURES = (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError)
#: 4対象の通知があった日に、その成績を数えられなかったときに投稿に入れる行。
FAILED_TEXT = "**4対象の成績**: 数えられませんでした（記録は reports/発走前の通知/logs の 地方4対象-<開催日>.log）。"


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Local4DayResults:
    """これまでの成績（``inner``。勝負のレースの買い目）と、4対象の通知した買い目の成績を、1つの投稿にまとめる。
    4対象の成績は、別のプロセス（results.py）が、通知の記録（``Local4Store``）の買い目を元DB の払戻で精算して、
    ``reports/発走前の通知/地方4対象/成績/<開催日>.json``（結果待ちのレースの数・投稿する文・添付する表）に書く。ここは、それを読むだけ。
    どちらかの成績を出せなくても、もう片方は出す。4対象の通知があった日に、その成績を数えられなかったら、投稿にそう書く（黙って抜かない）。"""

    def __init__(self, inner: DayResults, *, store: Local4Store | None = None, process: ForecastRunner | None = None,
                 folder: Path = LOCAL4_FOLDER / "成績", log: Callable[[str], None] = _stderr) -> None:
        self._inner = inner
        self._store = store or Local4Store()
        self._process = process or ForecastRunner(program=("python", "-W", "ignore", str(LOCAL4_RESULTS_SCRIPT)), log_name=LOCAL4_LOG_NAME,
                                                  run=ProcessTreeRun(RESULTS_SECONDS))
        self._folder = folder
        self._log = log

    def days(self, since: str, before: str) -> list[str]:
        return sorted(set(self._inner.days(since, before)) | set(self._store.days(since, before)))

    def waiting(self, day: str) -> int:
        """結果のまだ届いていないレースの数（これまでの成績の分と、4対象の分の合計）。"""
        summary = self._summary(day)
        return self._inner_waiting(day) + int((summary or {}).get(WAITING, 0))

    def build(self, day: str) -> RaceNotice:
        notices = [notice for notice in (self._inner_notice(day), self._own_notice(day)) if notice is not None]
        if not notices:
            raise LookupError(f"{day} の成績を出せる買い目がありません")
        return RaceNotice("\n\n".join(notice.text for notice in notices), tuple(path for notice in notices for path in notice.attachments))

    def _inner_waiting(self, day: str) -> int:
        try:
            return self._inner.waiting(day)
        except LookupError:
            return 0

    def _inner_notice(self, day: str) -> RaceNotice | None:
        try:
            return self._inner.build(day)
        except LookupError as error:
            self._log(f"{day}: これまでの成績は出しません。{error}")
            return None

    def _own_notice(self, day: str) -> RaceNotice | None:
        if not self._store.days(day, f"{day}~"):
            return None
        summary = self._summary(day)
        if summary is None:
            return RaceNotice(FAILED_TEXT)
        if not summary.get(TEXT):
            return None
        attachment = summary.get(ATTACHMENT)
        return RaceNotice(str(summary[TEXT]), (Path(attachment),) if attachment and Path(attachment).is_file() else ())

    def _summary(self, day: str) -> dict[str, Any] | None:
        """その日の 4対象の成績を数え直して読む。4対象の判断が無い日・数えられなかった日は None。"""
        if not self._store.days(day, f"{day}~"):
            return None
        path = self._folder / f"{day}.json"
        try:
            self._process.run(["--day", day, "--out", str(path)], f"{day} の4対象の成績", day)
            return json.loads(path.read_text(encoding="utf-8"))
        except _FAILURES as error:
            self._log(f"{day}: 4対象の成績を数えられませんでした。{error}")
            return None
