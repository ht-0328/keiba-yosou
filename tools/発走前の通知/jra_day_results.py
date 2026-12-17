"""中央のその日の成績: 道具「その日の結果」と同じ表を作ってファイルに書き、合計を Discord に投稿する文にする。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from 今週の予想.forecast_store import ForecastStore
from その日の結果.day_digest import DayDigest
from その日の結果.day_report import OUT_DIR, DayReport
from その日の結果.day_sheets import DaySheets

from 発走前の通知.notice_record_store import NoticeRecordStore
from 発走前の通知.race_notice import RaceNotice

#: 開催日のフォルダの名前の形（YYYY-MM-DD）。
_DAY_GLOB = "????-??-??"


class JraDayResults:
    """1日の終わりの段（``DayClosing``）に差し込む、中央の成績。読むのは今週の予想が書いた予想の結果（発走前の通知が最後に書いた版）と、
    通知の記録（``records``。投稿のときに保存した、通知した型・印・買い目・金額）と、元DB の着順・払戻。
    ``build`` は表（通知に出した買い目の表 ``TypeTables`` と、ほかの買い方の表 ``DayTables``）を ``reports/その日の結果/<開催日>.md`` に書き、
    文（``DayDigest``。通知に出した型ごとの買い目の成績）にそのファイルを添付する。通知の買い目は、通知の記録をそのまま精算する。
    通知の記録が1つも無い日は、今の決まりで判定し直した試算を ``reports/その日の結果/試算/<開催日>.md`` に書き、文に試算だと書く（``DaySheets``）。"""

    def __init__(self, store: ForecastStore | None = None, db_path: Path | None = None, out_dir: Path = OUT_DIR,
                 records: NoticeRecordStore | None = None) -> None:
        self._store = store or ForecastStore()
        self._report = DayReport(self._store, db_path, records)
        self._out = Path(out_dir)

    def days(self, since: str, before: str) -> list[str]:
        """``since`` 以上 ``before`` 未満（YYYY-MM-DD）で、予想の結果のある開催日を早い順に。"""
        folders = sorted(path for path in self._store.folder.glob(_DAY_GLOB) if path.is_dir() and since <= path.name < before)
        return [folder.name for folder in folders if self._has_forecast(folder)]

    def waiting(self, day: str) -> int:
        """予想はあるのに、着順か払戻のまだ届いていないレースの数。"""
        return sum(1 for _, result in self._report.read(date.fromisoformat(day)) if not result.finished)

    def build(self, day: str) -> RaceNotice:
        when = date.fromisoformat(day)
        results = self._report.read(when)
        if not results:
            raise LookupError(f"{day} の予想の結果がありません（{self._store.folder / day}）")
        sheet = DaySheets(self._out).write(when, results)
        return RaceNotice(DayDigest().text(when, list(sheet.results), sheet.totals, sheet.estimate), (sheet.path,))

    @staticmethod
    def _has_forecast(folder: Path) -> bool:
        """予想の結果のファイル（名前が rid の16桁の JSON。``ForecastStore.load_day`` と同じ見分け方）が1つでもあるか。中身は読まない。"""
        return any(path.stem.isdigit() for path in folder.glob("*.json"))
