"""地方の直前の買い目: 買い目と一緒に残した記録（入力・目的ごとの候補・そろえた確率・モデルの組ごとの判断）の成績。

    uv run python tools/地方の直前の買い目/notes.py                                  # 記録のある全部の日
    uv run python tools/地方の直前の買い目/notes.py --from 2027-01-01 --to 2027-03-31   # 期間を決める（採るかを決めるのは、次の四半期をまるごと）

通知は、買い目を決めるときに、買い目は変えずに次の記録を reports/発走前の通知/地方/<開催日>/<rid>.直前.json に残す。この道具は、それを確定着順と払戻で数える。
- 記録の数: 通知が書いたレースのうち、型を決めたもの・決められなかったもの（材料不足などの理由ごと）・記録のあるもの・着順のあるもの。欠けを隠さない。
- 目的ごとの候補: 勝ち候補（1番人気と 消 を除いた、勝つ確率1位）は 1着に来た率、穴の入着候補（5番人気以下の、3着以内の確率1位）は 3着以内に来た率を、
  同じ条件の人気最上位と、同じレースで比べる。差には、同じ開催日のレースをまとめて選び直した 95% の幅を付ける。
- そろえた確率の誤差: モデルの出した確率と、レース全体でそろえた確率（勝つ確率は合計 1、3着以内の確率は合計 3）の誤差を、同じ馬で比べる。
- モデルの組ごとの判断: 今のモデルを1本ずつに分けたものと、別の種で学んだ組（fit.py --check-seeds）の判断が、通知の判断とそろったレースと割れたレースの数と成績。
記録は、入れた日より前のファイルには無い（その分は「入力の記録の無いレース」に数える）。購入軸（今の ◎）の券種ごとの成績は results.py。
結果は標準出力と reports/地方の直前の買い目/notes.md。地方の元DB は読むだけ。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1]
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from 共通 import cli, render  # noqa: E402

from 地方の直前の買い目.late_note_data import LateNoteData  # noqa: E402
from 地方の直前の買い目.note_agreement_table import NoteAgreementTable  # noqa: E402
from 地方の直前の買い目.note_calibration_table import NoteCalibrationTable  # noqa: E402
from 地方の直前の買い目.note_candidate_table import NoteCandidateTable  # noqa: E402
from 地方の直前の買い目.note_coverage_table import NoteCoverageTable  # noqa: E402
from 地方の直前の買い目.saved_late_bets import DEFAULT_FOLDER, PROJECT  # noqa: E402

DEFAULT_OUT = PROJECT / "reports" / "地方の直前の買い目" / "notes.md"


def main(args: argparse.Namespace) -> None:
    data = LateNoteData.read(args.date_from, args.date_to, folder=args.folder, db_path=args.db)
    if not data.saved:
        raise LookupError(f"今の決まりで書いた直前の買い目のファイルがありません（{args.folder} の {args.date_from}〜{args.date_to}）")
    tables = [NoteCoverageTable().table(data), NoteCandidateTable().table(data), NoteCalibrationTable().table(data), NoteAgreementTable().table(data)]
    text = "\n\n".join(render.render(table, "markdown") for table in tables)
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
