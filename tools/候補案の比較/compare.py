"""候補案の比較: 通知には出さずに記録した候補案を、今の決まりと同じレースで比べる。

    uv run python tools/候補案の比較/compare.py --since 2026-12-19 --until 2027-03-31

読むのは、発走前の通知（中央）が投稿のときに保存した通知の記録（``reports/発走前の通知/通知の記録/中央/<開催日>/``。今の決まりの判断と、
同じ入力で作った候補案）と、元DB の着順・払戻・出走しなかった馬。通知の記録の無い日は数えない（保存した予想を判定し直して埋めない）。
出す表は、
1. 比べたレースの件数（投稿できた通知・結果の届いたレース・候補案の記録のあるレースなど。欠けを隠さない）、
2. 候補案「型に全頭の確率を使う」: 消 のいたレースの残りの馬の3着以内の確率の誤差（今は配り直した確率・候補は全頭の確率）と、
   型が変わるレースの数・1・2番人気の実際の入着・買い目の成績、
3. 候補案「複勝だけ別に決める」: ◎ と ☆ の複勝の、買った馬・当たった馬・回収率（今と候補と、片方だけが買った馬）。
差の区間は、同じ開催日のレースをまとめて選び直した95%区間。区間が 0 をまたぐ間は、採るかどうかを決めない。
採るかどうかは、決まりを固定したあとの、まだ見ていない期間（次の四半期など）で1度だけ決める。途中で線や案を変えたら、候補案の版を上げて分ける。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 共通 import cli  # noqa: E402

from 候補案の比較.candidate_days import CandidateDays  # noqa: E402
from 候補案の比較.coverage_report import CoverageReport  # noqa: E402
from 候補案の比較.place_candidate_report import PlaceCandidateReport  # noqa: E402
from 候補案の比較.type_candidate_report import TypeCandidateReport  # noqa: E402


def main(args) -> None:
    since, until = date.fromisoformat(args.since), date.fromisoformat(args.until) if args.until else date.today()
    if until < since:
        raise ValueError(f"--until（{until}）が --since（{since}）より前です")
    days = CandidateDays(db_path=args.db)
    races = days.read(since, until)
    if not days.counts["投稿できた通知のレース"]:
        raise LookupError(f"{since} 〜 {until} に、投稿できた通知の記録がありません（reports/発走前の通知/通知の記録/中央/）")
    cli.emit([CoverageReport().build(races, days.counts), *TypeCandidateReport().build(races), *PlaceCandidateReport().build(races)], args)


def build_parser():
    parser = cli.build_parser(__doc__, limit=None)
    parser.add_argument("--since", required=True, help="比べる期間の初めの開催日 YYYY-MM-DD")
    parser.add_argument("--until", help="比べる期間の終わりの開催日 YYYY-MM-DD（省略すると今日）")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
