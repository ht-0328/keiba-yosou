"""その日の結果: 開催日の全レースについて、予想（印・実際に買う買い目・印の買い目・AI＋ロジック予想・高配当の買い目・的中実績の公開ルール）と結果（着順・払戻）を突き合わせる。

    uv run python tools/その日の結果/results.py                    # 今日
    uv run python tools/その日の結果/results.py --date 2026-11-22  # その日
    uv run python tools/その日の結果/results.py --date 2026-11-22 --rejudge  # 今の決まりで判定し直した試算

読むのは、今週の予想が書いた予想の結果（``reports/今週の予想/<開催日>/<rid>.json``。発走前の通知が最後に書いた版）と、
発走前の通知が投稿のときに保存した通知の記録（``reports/発走前の通知/通知の記録/中央/<開催日>/``。通知した型・印・買い目・金額）と、
元DB の着順・払戻（速報で届いたものも読む。レースの 10〜30 分後に入る）。まだ結果の届いていないレースは「結果待ち」と出す。
先に、発走前の通知に出した買い目（レースの型ごとの買い目。``type_tables.py``）の表を2つ出す（レースごとの 型・型ごとの印・◎ の着順・買った額 → 戻った額と、
型ごと・3つの合計の成績。見送りのレースは数えない）。この2つは、通知の記録をそのまま精算する（保存した予想を今の決まりで判定し直さないので、
あとで決まりを変えても数字は変わらない）。通知の記録の無いレースは「通知の記録なし」と出し、合計に入れない。
通知の記録が1つも無い日（通知の記録を取り始める前の日など）と、``--rejudge`` を付けたときは、保存した予想を今の決まりで判定し直した試算を出す
（当時の通知の内容とは限らない。書く先は ``reports/その日の結果/試算/<開催日>.md`` で、通知の記録を精算した表とは混ぜない）。続けて、ほかの買い方の表を2つ出す。1. レースごと（印・1〜3着と印・◎ の着順・実際に買う買い目・AI の印の買い目・AI＋ロジック予想・高配当の買い目・公開ルール（全レースと勝負）の、買った額 → 戻った額）、
2. 合計（買い方ごとの買ったレース・当たったレース・投資・払戻・回収率。高配当の買い目は券種ごとと合計）。
高配当の買い目（予想「高配当の組が当たるかを予想」で選んだ、高配当の線以上の組）は 1点 100円で数える。予想に入っていないレース（前の版の予想・当日でない予想）は「買わない」。
印の買い目は、見込みの回収率 100% 以上（「買う」）のレースだけ数える。公開ルールは、全レースの段（直した ◎ の単勝 100円）と勝負の段（直した ◎ の期待値が線以上のレースの単勝と馬単 ◎→相手3頭を各 100円）を分けて数える。AI＋ロジック予想は、展開・クラスのロジックで見送ったレースを除く。
合計の表の下に、消の数と1着になった数を、AI だけの予想と AI＋ロジック予想（消のロジックで取り消した馬を除く）で並べて出す。
結果は ``reports/その日の結果/<開催日>.md``（試算は ``reports/その日の結果/試算/<開催日>.md``）にも書く。
発走前の通知（中央）は、その日の最後のレースのあとに同じ表を作って同じ場所に書き、合計を Discord に投稿する（``発走前の通知/jra_day_results.py``）。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 共通 import cli  # noqa: E402

from その日の結果.day_report import DayReport  # noqa: E402
from その日の結果.day_sheets import DaySheets  # noqa: E402


def main(args) -> None:
    day = date.fromisoformat(args.date) if args.date else date.today()
    results = DayReport(db_path=args.db).read(day)
    if not results:
        raise LookupError(f"{day} の予想の結果がありません（reports/今週の予想/{day}/）")
    sheets = DaySheets()
    sheet = sheets.estimate(day, results) if args.rejudge else sheets.write(day, results)
    cli.emit(list(sheet.tables), args)


def build_parser():
    parser = cli.build_parser(__doc__)
    parser.add_argument("--date", help="開催日 YYYY-MM-DD（省略すると今日）")
    parser.add_argument("--rejudge", action="store_true", help="通知の記録を使わず、保存した予想を今の決まりで判定し直した試算を出す")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
