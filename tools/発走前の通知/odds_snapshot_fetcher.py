"""中央の1レースの全券種のオッズを jvdata-store の jvstore で取り、元の記録のままファイルに残す（元DB には入れない）。"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from 発走前の通知.folders import STORE_PROJECT
from 発走前の通知.process_tree_run import ProcessTreeRun
from 発走前の通知.store_fetcher import RACE_DATASPEC
from 発走前の通知.uv_locator import child_env, uv_command

#: 1回の取り込みにかけてよい長さ（秒）。ふだんは 1〜2 秒。これを過ぎたら子・孫まで止める（次のレースの通知の取り込みを待たせないため）。
TIMEOUT_SECONDS = 30
#: jvstore の ``--only`` に渡す、どのレコードにも当たらない種別。表（DuckDB・CSV）には何も書かせず、元の記録（``--save-raw``）だけを受け取る。
_NO_TABLE = "NONE"


class OddsSnapshotFetcher:
    """``fetch`` は、速報の全賭式のオッズ（``0B30``）を1レース分取って ``target`` に置く。まだ発表が無ければ何も置かずに False。
    失敗と時間切れは ``RuntimeError``。

    残すのは JV-Data の元の記録（O1〜O6。1回で約 100KB）。表にするときは、jvdata-store で
    ``uv run jvstore parse <ファイル> --db <入れ先>.duckdb`` を使う。元DB（``jvdata.duckdb``）には入れないので、予想の読むデータは変わらない。

    ``link`` は、JV-Link を使う順番（通知の取り込み ``StoreFetcher`` と同じものを渡す）。同時に2つの取り込みを動かさない。
    """

    def __init__(self, *, link: AbstractContextManager | None = None, store_project: Path = STORE_PROJECT,
                 run: Callable[..., subprocess.CompletedProcess] | None = None, uv: str | None = None) -> None:
        self._link = link if link is not None else nullcontext()
        self._project = store_project
        self._run = run or ProcessTreeRun(TIMEOUT_SECONDS)
        self._uv = uv

    def fetch(self, rid: str, target: Path, log_path: Path) -> bool:
        """``log_path`` には、jvstore の出力を足す。"""
        with tempfile.TemporaryDirectory(prefix="受け取り中-", dir=target.parent) as folder:
            received = Path(folder)
            self._receive(rid, received, log_path)
            files = sorted(path for path in received.iterdir() if path.is_file())
            if not files:
                return False
            files[0].replace(target)
        return True

    def _receive(self, rid: str, folder: Path, log_path: Path) -> None:
        command = [self._uv or uv_command(), "run", "--project", str(self._project), "jvstore", "rt", "--dataspec", RACE_DATASPEC, "--key", rid,
                   "--save-raw", str(folder), "--only", _NO_TABLE, "--out", str(folder)]
        with self._link, log_path.open("a", encoding="utf-8") as output:
            try:
                done = self._run(command, cwd=self._project, env=child_env(), stdout=output, stderr=subprocess.STDOUT)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"{TIMEOUT_SECONDS} 秒たっても終わらないので止めました") from None
        if done.returncode != 0:
            raise RuntimeError(f"jvstore が終わりの番号 {done.returncode} で止まりました（記録: {log_path}）")
