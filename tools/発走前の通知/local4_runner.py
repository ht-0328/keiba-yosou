"""地方の4対象（ばんえい・交流重賞・高知ファイナル・南関東）の予想を、これまでの予想と並べて動かす。"""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path

from 発走前の通知.day_notifier_protocols import Runner
from 発走前の通知.folders import LOCAL4_DECIDE_SCRIPT, LOCAL4_LOG_NAME, LOCAL4_PREPARE_SCRIPT
from 発走前の通知.forecast_runner import ForecastRunner
from 発走前の通知.local4_store import Local4Store

#: 発走前の1レースの判断を待つ長さの上限（秒。ふつうは 20〜60 秒。これを超えたら、これまでの予想を通知する）。
DECIDE_SECONDS = 180
#: 朝の準備を待つ長さの上限（秒。ふつうは 10〜15 分。月の初めはモデルの学び直しで延びる）。
PREPARE_SECONDS = 3600
_FAILURES = (RuntimeError, subprocess.TimeoutExpired, OSError)


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Local4Runner:
    """4対象の予想は、研究「地方の4対象の予想」の決めた方式（analysis/live/decide.py）。これまでの予想（``inner``。地方の予想とばんえいの予想）は
    そのまま動かして記録を残し（並行記録の「今の方式」が読む）、4対象のレースの通知の文だけを決めた方式のものにする（``Local4Message``）。
    - 朝（``run_day``）: これまでの朝の準備のあとに、4対象の朝の準備（prepare.py。前の日までの表とモデルを作る）を動かす。
      失敗したら ``RuntimeError``（通知は続く。発走前の判断は、前に作った表で動く）。
    - 発走前（``run_race``）: これまでの予想と同時に、別のプロセスで 4対象の判断を作る（どちらも元DB を読むだけ）。4対象でないレースは、
      「対象外」とだけ書いてすぐ終わる。4対象の判断が失敗しても、これまでの予想で通知する。これまでの予想だけが失敗したときは、
      4対象の判断ができていれば、それを通知する。
    記録は ``reports/発走前の通知/logs/地方4対象-<開催日>.log``。"""

    def __init__(self, inner: Runner, *, store: Local4Store | None = None, decide: ForecastRunner | None = None,
                 prepare: ForecastRunner | None = None, log: Callable[[str], None] = _stderr) -> None:
        self._inner = inner
        self._store = store or Local4Store()
        self._decide = decide or ForecastRunner(program=("python", "-W", "ignore", str(LOCAL4_DECIDE_SCRIPT)), log_name=LOCAL4_LOG_NAME,
                                                run=partial(subprocess.run, timeout=DECIDE_SECONDS))
        self._prepare = prepare or ForecastRunner(program=("python", "-W", "ignore", str(LOCAL4_PREPARE_SCRIPT)), log_name=LOCAL4_LOG_NAME,
                                                  run=partial(subprocess.run, timeout=PREPARE_SECONDS))
        self._log = log

    def run_day(self, day: str, until: datetime | None = None) -> None:
        self._inner.run_day(day, until)
        limit = ["--until", until.isoformat(timespec="minutes")] if until is not None else []
        try:
            self._prepare.run(["--day", day, *limit], f"{day} の4対象の朝の準備", day)
        except _FAILURES as error:
            raise RuntimeError(f"4対象の朝の準備ができませんでした（発走前の予想は、前に作った表で続けます）。{error}") from error

    def run_race(self, rid: str, day: str) -> None:
        self._store.clear(rid)
        worker = threading.Thread(target=self._decide_race, args=(rid, day), daemon=True)
        worker.start()
        try:
            self._inner.run_race(rid, day)
        except Exception as error:
            worker.join()
            if not self._store.ready(rid):
                raise
            self._log(f"{rid}: これまでの予想は失敗しましたが、4対象の予想ができたので、それを通知します。{error}")
            return
        worker.join()

    def log_path(self, day: str) -> Path:
        return self._inner.log_path(day)

    def _decide_race(self, rid: str, day: str) -> None:
        path = self._store.path(rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._decide.run([rid, "--out", str(path)], f"{rid} の4対象の予想", day)
        except _FAILURES as error:
            self._log(f"{rid}: 4対象の予想を作れませんでした（これまでの予想を通知します）。{error}")
