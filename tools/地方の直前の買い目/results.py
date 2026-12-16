"""地方の直前の買い目: 発走前の通知が実際に出した買い目の成績（実際の通知の時刻のオッズで決めた買い目を、確定の払戻で数える）。

    uv run python tools/地方の直前の買い目/results.py                                  # 今の決まりで書いた買い目の全部の日
    uv run python tools/地方の直前の買い目/results.py --from 2027-01-01 --to 2027-01-31   # 期間を決める

買い目は発走前の通知が reports/発走前の通知/地方/<開催日>/<rid>.直前.json に書いたもの（人が記録するものは無い）。
数えるのは、今の決まり（荒れそうなレースで、1番人気以外の軸から 6つの券種を買う）で書いたファイルだけ。前の決まりで書いたファイルは、買う馬の選び方が違うので入れない。
払戻は元DB の払戻の表。結果のまだ無いレースは数えない。結果は標準出力と reports/地方の直前の買い目/results.md。
発走前の通知（地方）は、その日の最後のレースのあとに同じ表を作って同じ場所に書き、その日と通算の成績を Discord に投稿する
（``発走前の通知/local_day_results.py``）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1]
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from 共通 import cli, render  # noqa: E402

from 地方の直前の買い目.late_record import DEFAULT_OUT, LateRecord  # noqa: E402
from 地方の直前の買い目.late_summary import LateSummary  # noqa: E402
from 地方の直前の買い目.saved_late_bets import DEFAULT_FOLDER  # noqa: E402


def main(args: argparse.Namespace) -> None:
    record = LateRecord.read(args.date_from, args.date_to, folder=args.folder, db_path=args.db)
    if not record.saved:
        raise LookupError(f"今の決まりで書いた直前の買い目のファイルがありません（{args.folder} の {args.date_from}〜{args.date_to}）")
    table = LateSummary().table(record.settled, f"地方の直前の買い目: 実際の通知の成績（{record.days[0]}〜{record.days[-1]}）", record.note())
    text = render.render(table, "markdown")
    render.write(text, args.out, fmt="markdown")
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--from", dest="date_from", default="0000-00-00", help="最初の開催日 YYYY-MM-DD（既定: 最初から）")
    parser.add_argument("--to", dest="date_to", default="9999-99-99", help="最後の開催日 YYYY-MM-DD（既定: 最後まで）")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER, help=f"通知が買い目を書いたフォルダ（既定: {DEFAULT_FOLDER}）")
    parser.add_argument("--db", type=Path, default=None, help="地方の元DB のパス（既定: ../nvdata-store/nvdata.duckdb か環境変数 YOSOU_LOCAL_DB）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"結果を書く先（既定: {DEFAULT_OUT}）")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
