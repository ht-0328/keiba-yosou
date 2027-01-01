"""帯狙いの仮想運用で使う、馬ごとの段ごとの点数（s1・s2・s3）を作る（研究「帯狙いの検証2027」の H37 の点数。オッズを使わない）。

    uv run python tools/帯狙い/stage_scores.py                      # 元DB を写して、点数のまだ無い開催日（2026-12-14 から先）の点数を作る
    uv run python tools/帯狙い/stage_scores.py --from 2027-01-05    # この開催日から先だけを作る
    uv run python tools/帯狙い/stage_scores.py --copy <写し>        # もうある元DB の写しを使う（写さない）

点数は、研究が固定したモデルと重み（reports/帯狙い/2027検証/固定した値/。研究の forward_freeze.py が作る）を、材料の表に当てて出す。
材料の表は、元DB の写しから、本番の当日のモデルの学習用の表と同じ部品で作る（確定成績のあるレースだけが入るので、その日の最終レースのあとに動かす）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/仮想運用/点数/<開催日>.parquet``（列 race_id・no・s1・s2・s3。書いたら上書きしない）。
元DB は写すときに読むだけ（約 9GB を置き場所の下に写し、終わったら消す。数分かかる）。通知の動いていない時間に動かす。
virtual.py は、記録する前にこの処理を自分で呼ぶ（点数の無い開催日があるとき）。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

from 帯狙い.stage_score_run import SCORE_FIRST_DAY, StageScoreRun  # noqa: E402
from 帯狙い.stage_scorer import DEFAULT_VALUES, StageScorer  # noqa: E402
from 帯狙い.virtual_store import DEFAULT_FOLDER, VirtualStore  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--from", dest="first", type=date.fromisoformat, default=SCORE_FIRST_DAY, help=f"最初の開催日（既定: {SCORE_FIRST_DAY}）")
    parser.add_argument("--db", type=Path, default=None, help="元DB のパス（既定: ../jvdata-store/jvdata.duckdb か環境変数 YOSOU_DB）")
    parser.add_argument("--copy", type=Path, default=None, help="もうある元DB の写し（渡すと写さない）")
    parser.add_argument("--values", type=Path, default=DEFAULT_VALUES, help="研究が固定した値の置き場所")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FOLDER, help="仮想運用の置き場所（既定: reports/帯狙い/2027検証/仮想運用）")
    args = parser.parse_args(argv)
    written = StageScoreRun(VirtualStore(args.out_dir), StageScorer(args.values), args.db).run(args.first, args.copy)
    print(f"点数を書いた開催日: {len(written)}（{', '.join(written) or 'なし'}）")


if __name__ == "__main__":
    main()
