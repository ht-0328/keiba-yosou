"""jvdata-store の jvstore（地方は nvdata-store の nvstore）を別プロセスで動かして、出馬表と速報を元DB に入れる。"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from 発走前の通知.folders import LOCAL_STORE_DB, LOCAL_STORE_PROJECT, STORE_DB, STORE_PROJECT
from 発走前の通知.uv_locator import child_env, uv_command

#: 発走前に開催日単位で取り直す速報（jvdata-store の realtime と同じ並び）:
#: 出馬表の更新（取消・騎手変更）、天候と馬場状態（発走時刻の変更も）、馬体重、マイニング予想（直前予想）。
DAY_DATASPECS: tuple[str, ...] = ("0B15", "0B14", "0B11", "0B13", "0B17")
#: 発走前にそのレースだけ取り直す速報: 全賭式のオッズ。
RACE_DATASPEC = "0B30"
#: 地方の発走前にそのレースだけ取る時系列オッズ（単勝・複勝・枠連の発売中の全部の断面）。直前の買い目（型・印・買い目を決める流れ）がオッズの動きを見るのに使う。
#: 要求キーは 12 桁（開催日 8 桁＋競馬場コード 2 桁＋レース番号 2 桁）。
HISTORY_DATASPEC = "0B41"
#: レースのあとに結果を取り込む速報: 速報レース情報（当日は着順と払戻が入る。発走の 10〜30 分後に届く）。
RESULT_DATASPEC = "0B15"
#: WIN5 の速報（対象5レース・キャリーオーバー）。キーは開催日。WIN5 の無い日は「該当データなし」で終わる。
WIN5_DATASPEC = "0B51"
#: 地方（nvdata-store の realtime と同じ並び。地方競馬DATA にマイニング予想は無い）: 出馬表の更新、天候と馬場状態、馬体重。
LOCAL_DAY_DATASPECS: tuple[str, ...] = ("0B15", "0B14", "0B11")
#: 地方の出馬表の取り込みで取る蓄積系（生産者マスタ DIFF は予想に要らず、取るのに時間がかかるので外す）。
LOCAL_SYNC_ARGUMENTS: tuple[str, ...] = ("--dataspec", "RACE,DIFN,SNAP")
#: 地方（nvdata-store の realtime と同じ並び。地方競馬DATA にマイニング予想は無い）: 出馬表の更新、天候と馬場状態、馬体重。
LOCAL_DAY_DATASPECS: tuple[str, ...] = ("0B15", "0B14", "0B11")
#: 地方の出馬表の取り込みで取る蓄積系（生産者マスタ DIFF は予想に要らず、取るのに時間がかかるので外す）。
LOCAL_SYNC_ARGUMENTS: tuple[str, ...] = ("--dataspec", "RACE,DIFN,SNAP")
#: 失敗したときに知らせる、出力の最後の行数。
_TAIL_LINES = 5


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class StoreFetcher:
    """取り込みの中身は jvdata-store（地方は nvdata-store）の責務で、ここは jvstore（nvstore）のコマンドを呼ぶだけ（地方は ``local()``）。
    朝は出馬表（``jvstore sync``）とその日の速報（``jvstore realtime``。全レースのオッズまで取るので 20〜30 秒）と、中央は
    その日の全レースの時系列オッズ（``jvstore timeseries``。前日の発売からの途中のオッズ。当日の予想をオッズの動きで直すのに使う。10 秒ほど）、
    発走前は開催日単位の速報 5 種類とそのレースのオッズ（``jvstore rt``。合わせて 10 秒ほど）。
    WIN5 の前は、速報の WIN5（0B51）と、開催日単位の速報と対象レース5つのオッズ（中央だけ）。
    失敗したら、出力の最後の数行を添えて ``RuntimeError``。
    ``link`` は、JV-Link を使う順番（同じ糸の中で重ねて取れる ``threading.RLock``）。別の糸でオッズを残すとき（``OddsSnapshotWatch``）に同じものを渡し、
    2つの取り込みを同時に動かさない。発走前の取り込みは、終わるまで順番を離さない（間に別の取り込みを挟ませない）。
    """

    def __init__(self, *, store_project: Path = STORE_PROJECT, db_name: str = STORE_DB,
                 log: Callable[[str], None] = _stderr, run: Callable[..., subprocess.CompletedProcess] = subprocess.run, uv: str | None = None,
                 tool: str = "jvstore", day_dataspecs: tuple[str, ...] = DAY_DATASPECS, sync_arguments: tuple[str, ...] = (),
                 eve_odds: bool = True, history: Callable[[str], Path] | None = None, link: AbstractContextManager | None = None) -> None:
        self._project = store_project
        self._db = db_name
        self._tool = tool
        self._day_dataspecs = day_dataspecs
        self._sync_arguments = sync_arguments
        self._eve_odds = eve_odds
        self._history = history
        self._link = link if link is not None else nullcontext()
        self._log = log
        self._run_process = run
        self._uv = uv

    @classmethod
    def local(cls, **options) -> StoreFetcher:
        """地方: nvdata-store の nvstore を呼ぶ。開催日単位の速報は 3 種類、出馬表の取り込みは RACE・DIFN・SNAP だけ。
        ``history``（レースの rid → 時系列オッズを貯める DuckDB のパス）を渡すと、発走前にそのレースの時系列オッズも取る。"""
        return cls(store_project=LOCAL_STORE_PROJECT, db_name=LOCAL_STORE_DB, tool="nvstore", day_dataspecs=LOCAL_DAY_DATASPECS,
                   sync_arguments=LOCAL_SYNC_ARGUMENTS, eve_odds=False, **options)

    def sync(self) -> None:
        """今週の出馬表など、蓄積系の差分を取り込む。"""
        self._run(["sync", *self._sync_arguments], f"出馬表の取り込み（{self._tool} sync）")

    def fetch_day(self, day: str) -> None:
        """その日の速報を全部（出馬表の更新・天候馬場・馬体重・マイニング予想・全レースのオッズ）取り込む。中央は、その日の全レースの
        時系列オッズ（前日の発売からの途中のオッズ。速報のオッズで締め切り前の断面がもうあるレースも取るので ``--refetch``）も取り込む。"""
        self._run(["realtime", "--db", self._db, "--date", day], f"速報の取り込み（{day}）")
        if self._eve_odds:
            self._run(["timeseries", "--from", day, "--to", day, "--db", self._db, "--refetch"], f"時系列オッズの取り込み（{day}）")

    def fetch_race(self, day: str, rid: str) -> None:
        """発走前に、開催日単位の速報とそのレースのオッズだけを取り直す。"""
        self.fetch_races(day, (rid,))

    def fetch_races(self, day: str, rids: tuple[str, ...]) -> None:
        """開催日単位の速報を1回と、レースごとのオッズを取り直す（WIN5 の対象レース5つなど）。
        開催日単位の速報は、1種類が取れなくても残りを取って続ける（前に取り込んだ分で予想する）。
        レースのオッズが取れないときは止める。"""
        key = day.replace("-", "")
        with self._link:
            for dataspec in self._day_dataspecs:
                self._fetch_day_dataspec(dataspec, key, day)
            for rid in rids:
                self._run(["rt", "--dataspec", RACE_DATASPEC, "--key", rid, "--db", self._db], f"速報 {RACE_DATASPEC}（{rid}）")
                self._fetch_history(rid)

    def _fetch_day_dataspec(self, dataspec: str, key: str, day: str) -> None:
        """開催日単位の速報を1種類取り直す。失敗しても通知は止めない（提供元がその種類だけ返さない日がある）。"""
        try:
            self._run(["rt", "--dataspec", dataspec, "--key", key, "--db", self._db], f"速報 {dataspec}（{day}）")
        except RuntimeError as error:
            self._log(f"速報 {dataspec} を取れませんでした（前に取り込んだ分で続けます）。{error}")

    def _fetch_history(self, rid: str) -> None:
        """そのレースの時系列オッズを、元DB とは別の DuckDB に取り込む（``history`` を渡したときだけ）。
        失敗しても通知は止めない（買い目が「なし」になり、印は予想の確率だけで付く）。"""
        if self._history is None:
            return
        path = self._history(rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        key = rid[:10] + rid[14:16]
        try:
            self._run(["rt", "--dataspec", HISTORY_DATASPEC, "--key", key, "--db", str(path)], f"時系列オッズ {HISTORY_DATASPEC}（{rid}）")
        except RuntimeError as error:
            self._log(f"時系列オッズを取れませんでした（直前の買い目は出せません）。{error}")

    def fetch_results(self, day: str) -> None:
        """その日の結果（着順・払戻）の速報を取り込む。その日の成績を数える前に呼ぶ。取れなくても止めない（元DB にある結果で数える）。"""
        self._fetch_day_dataspec(RESULT_DATASPEC, day.replace("-", ""), day)

    def fetch_win5(self, day: str) -> None:
        """その日の速報の WIN5（対象5レース・キャリーオーバー）を取り込む（jvstore realtime も取るが、朝の取り込みの後に発表される
        こともあるので、WIN5 の前にも取り直す）。"""
        self._run(["rt", "--dataspec", WIN5_DATASPEC, "--key", day.replace("-", ""), "--db", self._db], f"速報 {WIN5_DATASPEC}（{day}）")

    def _run(self, arguments: list[str], label: str) -> None:
        command = [self._uv or uv_command(), "run", "--project", str(self._project), self._tool, *arguments]
        with self._link:
            started = time.monotonic()
            result = self._run_process(command, cwd=self._project, env=child_env(), capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", check=False)
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-_TAIL_LINES:])
            raise RuntimeError(f"{label}に失敗しました:\n{tail}")
        self._log(f"{label}が終わりました（{time.monotonic() - started:.0f} 秒）")
