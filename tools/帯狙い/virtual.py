"""帯狙いの仮想運用: 今までの予想と並べて、帯狙い専用の買い目を発走前の入力だけで決めて記録し、あとで精算して成績を出す（実際には買わない）。

    uv run python tools/帯狙い/virtual.py                                  # 今日の開催を記録して、精算できる分を精算し、成績を出す
    uv run python tools/帯狙い/virtual.py --date 2027-01-05                # その日だけ
    uv run python tools/帯狙い/virtual.py --from 2026-12-19 --to 2026-12-27   # 保存してある予想のある日をまとめて
    uv run python tools/帯狙い/virtual.py --report-only                    # 元DB を開かず、今ある記録と精算から成績だけ作り直す
    uv run python tools/帯狙い/virtual.py --task                           # 自動実行用: 直近14日のまだ記録していない日を記録して精算する

帯 = 1レースの的中した券の払戻の合計が 100万円以上。決まりは研究「帯狙いの検証2027」（research/帯狙いの検証2027/docs/）で決めた値で、
この道具の中では変えられない（引数で線や余裕を替えない。替えるときは研究で決め直して virtual_rules.py を直す）。

1. 記録: 保存してある当日の予想（reports/今週の予想/<開催日>/<rid>.json。発走前の通知が作る）と、その予想を作った時刻までに発表された
   3連単のオッズ（元DB の時系列。基準時刻より後の値は見ない）から、買い方（合2・合・予・市）ごとに買い目と金額を決めて書く。
   1レース 10,000円・1日 20,000円（買い方ごとに別の財布）。着順・払戻・確定オッズは読まない。1回書いた記録は上書きしない。
2. 精算: 払戻の届いたレースを、3連単の確定の払戻で精算する。同じレースの通知の買い目（通知の記録）も全券種の払戻で精算して並べる。
3. 成績: 買い方ごとの帯の回数・投資・払戻・回収率・最大の連敗・落ち込みと、発走前の板の全部の組の当たり方を <置き場所>/成績.md に書く。

この道具は、実際の購入・自動投票・通知・本番の設定に何も書かない（読むだけ）。出力は reports/帯狙い/2027検証/仮想運用/ の下だけ。
通知が動いている時間は元DB を使う処理が遅れの元になるので、その日の最終レースのあとに動かす。
``--task``（タスク スケジューラ用。``virtual_task.bat`` が付ける）は、中央の通知が動いていれば何もせずに終わる（次の回が追いかける）。
"""

from __future__ import annotations

import contextlib
import os
import sys
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0])]

from 共通 import cli, db, render  # noqa: E402

from その日の結果.day_payouts import DayPayouts  # noqa: E402
from 今週の予想.forecast_store import DEFAULT_FOLDER as DEFAULT_FORECASTS, ForecastStore  # noqa: E402
from 帯狙い.notice_watch import NoticeWatch  # noqa: E402
from 帯狙い.virtual_board import VirtualBoard  # noqa: E402
from 帯狙い.virtual_board_check import VirtualBoardCheck  # noqa: E402
from 帯狙い.virtual_recorder import VirtualRecorder  # noqa: E402
from 帯狙い.virtual_report import VirtualReport  # noqa: E402
from 帯狙い.virtual_settler import DEFAULT_NOTICES, VirtualSettler  # noqa: E402
from 帯狙い.virtual_store import DEFAULT_FOLDER, REPORT_PAGE, VirtualStore  # noqa: E402


#: ``--task`` がさかのぼって記録する日数（PC が止まっていた日の分を、次の回が拾う）と、仮想運用の最初の日（これより前の日は記録しない。
#: 2026年の分は、研究が別の置き場所に写しを作る）。
TASK_DAYS = 14
TASK_FIRST_DAY = date(2027, 1, 1)


#: ``--task`` の進み具合を残すフォルダ（記録の置き場所の下）。
TASK_LOGS = "logs"


def main(args) -> None:
    if args.task:
        _run_task(args, NoticeWatch())
        return
    _run(args)


def _run_task(args, watch: NoticeWatch) -> None:
    """自動実行の1回分。進み具合（標準エラーに出す文）を ``<置き場所>/logs/task-<今日>.log`` に足す。中央の通知が動いていれば何もしない。"""
    folder = VirtualStore(args.out_dir).folder / TASK_LOGS
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"task-{date.today().isoformat()}.log").open("a", encoding="utf-8") as log, contextlib.redirect_stderr(log):
        print(f"--- {datetime.now().isoformat(timespec='seconds')} ---", file=sys.stderr)
        if watch.jra_running():
            print("中央の発走前の通知が動いているので、何もせずに終わります（元DB を開くと通知の取り込みが失敗するため）。", file=sys.stderr)
            return
        try:
            _run(args)
        except Exception:
            traceback.print_exc(file=log)
            raise


def _run(args) -> None:
    store = VirtualStore(args.out_dir)
    if not args.report_only:
        _record_and_settle(store, args)
    records, settlements = store.records(), store.settlements()
    tables = [*VirtualReport().tables(records, settlements), VirtualBoardCheck(store).table(records, settlements)]
    store.folder.mkdir(parents=True, exist_ok=True)
    page = store.folder / REPORT_PAGE
    page.write_text(render.render(tables) + "\n", encoding="utf-8", newline="\n")
    cli.emit(tables, args)
    print(f"\n保存先: {store.folder}", file=sys.stderr)
    if args.open:
        os.startfile(page)  # noqa: S606  Windows で既定のアプリ（Markdown を開くアプリ）で開く


def _record_and_settle(store: VirtualStore, args) -> None:
    forecasts = ForecastStore(args.forecasts)
    with db.open_db(args.db) as con:
        board = VirtualBoard(con)
        recorder = VirtualRecorder(store, board)
        for day in days(forecasts.folder, args, date.today()):
            written = recorder.record_day(forecasts.load_day(day))
            print(f"{day}: {written} レースを記録しました", file=sys.stderr, flush=True)
        for day in _unsettled_days(store):
            settler = VirtualSettler(board.payouts(day), DayPayouts().read(con, day), args.notices)
            settled = [settlement for settlement in (settler.settle(record, datetime.now()) for record in _unsettled(store, day.isoformat()))
                       if settlement is not None]
            for settlement in settled:
                store.write_settlement(settlement)
            print(f"{day}: {len(settled)} レースを精算しました", file=sys.stderr, flush=True)


def days(forecasts: Path, args, today: date) -> list[date]:
    """記録する開催日。``--from``・``--to`` があれば、その間で保存してある予想のある日。``--task`` は今日までの ``TASK_DAYS`` 日（``TASK_FIRST_DAY`` より前は除く）。
    どれも無ければ ``--date``（省略すると今日）。"""
    if args.task and args.date_from is None and args.date_to is None:
        low, high = max(today - timedelta(days=TASK_DAYS), TASK_FIRST_DAY).isoformat(), today.isoformat()
    elif args.date_from is None and args.date_to is None:
        return [date.fromisoformat(args.date) if args.date else today]
    else:
        low, high = args.date_from or "0000-00-00", args.date_to or "9999-99-99"
    names = sorted(path.name for path in forecasts.iterdir() if path.is_dir() and low <= path.name <= high) if forecasts.is_dir() else []
    return [date.fromisoformat(name) for name in names if _is_day(name)]


def _is_day(name: str) -> bool:
    try:
        date.fromisoformat(name)
    except ValueError:
        return False
    return True


def _unsettled_days(store: VirtualStore) -> list[date]:
    return [date.fromisoformat(day) for day in store.days() if _unsettled(store, day)]


def _unsettled(store: VirtualStore, day: str) -> list[dict]:
    """その日の、対象で、まだ精算していない記録。"""
    return [record for record in store.records(day) if not record["対象外の理由"] and not store.has_settlement(record["rid"])]


def _parser():
    parser = cli.build_parser(__doc__, limit=None)
    parser.add_argument("--date", default=None, help="開催日 YYYY-MM-DD（省略すると今日）")
    parser.add_argument("--from", dest="date_from", default=None, help="この日から（保存してある予想のある日をまとめて記録する）")
    parser.add_argument("--to", dest="date_to", default=None, help="この日まで")
    parser.add_argument("--report-only", action="store_true", help="元DB を開かず、今ある記録と精算から成績だけ作り直す")
    parser.add_argument("--task", action="store_true", help="自動実行用: 中央の通知が動いていれば何もしない。動いていなければ直近14日のまだ記録していない日を記録して精算する")
    parser.add_argument("--forecasts", type=Path, default=DEFAULT_FORECASTS, help="今週の予想が保存した結果の置き場所（既定: reports/今週の予想）")
    parser.add_argument("--notices", type=Path, default=DEFAULT_NOTICES, help="通知の記録の置き場所（既定: reports/発走前の通知/通知の記録/中央）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FOLDER, help="記録を書く置き場所（既定: reports/帯狙い/2027検証/仮想運用）")
    parser.add_argument("--open", action="store_true", help="終わったら、成績の表（<置き場所>/成績.md）を既定のアプリで開く")
    return parser


if __name__ == "__main__":
    cli.run(_parser(), main)
