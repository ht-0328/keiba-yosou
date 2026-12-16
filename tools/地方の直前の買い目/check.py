"""地方の直前の買い目: 過去のレースでの成績を、時間の順を守って確かめる（3か月ごとに、それより前のレースだけで学び直す）。

    uv run python tools/地方の直前の買い目/check.py                       # 勝負のレースの 6つの券種と合計の、期間ごとの回収率と、期待度ごとの成績（15〜20分）
    uv run python tools/地方の直前の買い目/check.py --likeness 0.6 --share 0.65 --field-min 9
    uv run python tools/地方の直前の買い目/check.py --opponents 6 --near-opponents 2   # 相手の頭数を変える

払戻は確定の値（元DB の払戻の表）。印と買い目は学習用の表の断面（締め切りの約12分前。当日の予想に渡したオッズと同じ時刻）のオッズと予想だけで決める
（消 → 人気の割れ具合 → 軸 → 型 → 印 → 買い目。``LateFlow``）。同じオッズの馬が来た率の物差しも、区切りごとに、それより前のレースだけで作る。
2つめの表は、全レースを地方の期待度（線への近さの S・A・B・C。設計書「買うレースと買い目を決める」の 11）で分けた、軸の馬の単勝の成績。
結果は標準出力と reports/地方の直前の買い目/check.md。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1]
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from 共通 import cli, db, render  # noqa: E402

from yosou.shared.race_grade import LocalExpectationScale  # noqa: E402

from 地方の直前の買い目.late_columns import RACE_DATE, RACE_ID  # noqa: E402
from 地方の直前の買い目.late_flow import LateFlow  # noqa: E402
from 地方の直前の買い目.late_grade_table import LateGradeTable  # noqa: E402
from 地方の直前の買い目.late_payouts import LatePayouts  # noqa: E402
from 地方の直前の買い目.late_rule import FIELD_MIN, LIKENESS_LINE, NEAR_OPPONENTS, OPPONENTS, PAYBACK_LINE, SHARE_LINE, LateRule  # noqa: E402
from 地方の直前の買い目.late_settlement import LateSettlement  # noqa: E402
from 地方の直前の買い目.late_summary import LateSummary  # noqa: E402
from 地方の直前の買い目.late_training_table import DEFAULT_PATH, LateTrainingTable  # noqa: E402
from 地方の直前の買い目.late_walk_forward import LateWalkForward  # noqa: E402

DEFAULT_OUT = _TOOLS.parent / "reports" / "地方の直前の買い目" / "check.md"


def main(args: argparse.Namespace) -> None:
    rule = LateRule(args.field_min, args.share, args.likeness, args.payback, args.opponents, args.near_opponents)
    flow = LateFlow(rule)
    scored = LateWalkForward().run(LateTrainingTable(args.table).load())
    picks = [(str(rid), pick) for rid, race in scored.groupby(RACE_ID) for pick in flow.decide(race).picks]
    day_from, day_to = f"{scored[RACE_DATE].min():%Y%m%d}", f"{scored[RACE_DATE].max():%Y%m%d}"
    with db.open_db(args.db, default=db.LOCAL) as con:
        payouts = LatePayouts.load(con, day_from, day_to)
    note = (f"勝負のレースは、{rule.field_min}頭以上・1〜3番人気の支持 {rule.share_line:.0%} 未満で、軸の馬（1番人気と 消 を除いた、買う馬らしさ1位）が "
            f"買う馬らしさ {rule.likeness_line} 以上・戻りの見込み {rule.payback_line} 以上。相手は、軸と 消 を除いた馬の、3着以内の確率の高い順。"
            f"近い相手は上から {rule.near_opponents} 頭、相手は上から {rule.opponents} 頭。単勝 軸・馬単 軸 → 近い相手・3連単 軸 → 近い相手 → 相手・"
            f"ワイド 軸 − 近い相手・馬連 軸 − 近い相手・3連複 軸 − 近い相手 − 相手（同じ馬が2回入る組は無い）。"
            f"1点 100円。{scored[RACE_ID].nunique():,} レースのうち買ったのは {len({rid for rid, _ in picks}):,} レース。")
    table = LateSummary().table(LateSettlement(payouts).settle(picks), "地方の直前の買い目: 時間の順を守った過去の成績", note)
    grade_note = (f"レースごとに、軸の馬の単勝を 100円買ったときの成績。線への近さは、買う馬らしさ ÷ {rule.likeness_line}・戻りの見込み ÷ {rule.payback_line}・"
                  f"頭数 ÷ {rule.field_min}・{rule.share_line} ÷ 1〜3番人気の支持 のいちばん小さい値。{LocalExpectationScale.legend()}。")
    grades = LateGradeTable(flow).table(scored, payouts.wins, "地方の期待度ごとの成績: 軸の馬の単勝", grade_note)
    text = "\n\n".join(render.render(part, "markdown") for part in (table, grades))
    render.write(text, args.out, fmt="markdown")
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--table", type=Path, default=DEFAULT_PATH, help=f"学習用の表（既定: {DEFAULT_PATH}）")
    parser.add_argument("--field-min", type=int, default=FIELD_MIN, help=f"勝負のレースの頭数の下の線（既定: {FIELD_MIN}）")
    parser.add_argument("--share", type=float, default=SHARE_LINE, help=f"勝負のレースの、1〜3番人気の支持の上の線。これ未満で買う（既定: {SHARE_LINE}）")
    parser.add_argument("--likeness", type=float, default=LIKENESS_LINE, help=f"軸の馬の、買う馬らしさの線（既定: {LIKENESS_LINE}）")
    parser.add_argument("--payback", type=float, default=PAYBACK_LINE, help=f"軸の馬の、戻りの見込みの線（既定: {PAYBACK_LINE}）")
    parser.add_argument("--opponents", type=int, default=OPPONENTS, help=f"3連単の 3着・3連複の 3頭めの相手の頭数。近い相手も数に入る（既定: {OPPONENTS}）")
    parser.add_argument("--near-opponents", type=int, default=NEAR_OPPONENTS,
                        help=f"近い相手（馬単・ワイド・馬連の相手 ＝ 3連単の 2着 ＝ 3連複の 2頭め）の頭数（既定: {NEAR_OPPONENTS}）")
    parser.add_argument("--db", type=Path, default=None, help="地方の元DB のパス（既定: ../nvdata-store/nvdata.duckdb か環境変数 YOSOU_LOCAL_DB）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"結果を書く先（既定: {DEFAULT_OUT}）")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
