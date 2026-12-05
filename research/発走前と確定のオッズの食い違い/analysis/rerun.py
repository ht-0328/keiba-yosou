"""対象のレースを、1つのオッズの状態で予想し直す。

    uv run python research/発走前と確定のオッズの食い違い/analysis/rerun.py --state 通知のとき --copy <通知のときの状態の写し>
    uv run python research/発走前と確定のオッズの食い違い/analysis/rerun.py --state 確定 --copy <確定の状態の写し>
    uv run python research/発走前と確定のオッズの食い違い/analysis/rerun.py --state 通知のとき・券種なし --copy <通知のときの状態の写し>
    … --part 1/3    # レースを3つに分けたうちの1つめだけ（写しを分けて、同時に動かすとき）

写しは ``prepare_copy.py`` でその状態にそろえたもの。1つの写しを、同時に2つのプロセスで開かない（DB ごとに1つずつ開く決まり）。
予想は、本番の道具「今週の予想」と同じ部品（``RaceForecaster``）と同じ学習済みモデルで、当日の時点で作る。
「通知のとき・券種なし」は、券種のオッズの有無の確かめ方を「いつも無い」（``PoolOddsUnused``。地方の通知が直前の買い目の材料に
使っている）に差し替えて、券種の支持を使わないモデルで予想する。
各馬の近走の文に付ける回顧の不利は、回顧の DB（``reports/回顧/review.duckdb``）をプロセスごとに写したものから読む
（予想の部品は回顧の DB を書ける形で開くので、本番の DB を同時に動くプロセスで開き合わないため）。スピード指数の写しも同じ理由で分ける。
結果は ``reports/発走前と確定のオッズの食い違い/予想/<状態の名前>/``。写しの DB を読み続ける重い処理なので、発走前の通知（中央も地方も）が
動いている間は動かさない（同時に何本も動かすと、通知の取り込みが遅れて通知が出なくなる）。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "src"), str(PROJECT / "research")]

from yosou.review import DEFAULT_REVIEW_DB, ReviewStore  # noqa: E402
from yosou.shared.dataset import PoolOddsUnused  # noqa: E402
from yosou.shared.workflow import prediction_workflow  # noqa: E402
from 今週の予想.model_folders import DEFAULT_FAVORITE_MODELS, DEFAULT_MODELS  # noqa: E402
from 今週の予想.race_forecaster import RaceForecaster  # noqa: E402

from 発走前と確定のオッズの食い違い.analysis.folders import FIGURE_CACHES, REVIEW_COPIES  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.odds_state import OddsState  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.race_parts import RaceParts  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.race_rerun import RaceRerun  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.target_races import TargetRaces  # noqa: E402


def main(args: argparse.Namespace) -> None:
    state, part = OddsState.parse(args.state), RaceParts.parse(args.part)
    if state.pool_free:
        prediction_workflow.PoolAvailability = PoolOddsUnused
    own = f"{state.label}-{part.label}"
    forecaster = RaceForecaster(DEFAULT_MODELS, DEFAULT_FAVORITE_MODELS, figure_cache=FIGURE_CACHES / own, review_store=_review_copy(own))
    rerun = RaceRerun(state, args.copy, forecaster)
    races = part.of(TargetRaces().load())
    done = rerun.run(races)
    print(f"対象 {len(races)} レースのうち、予想し直したレース {len(done)}。置き場所: {rerun.out}")


def _review_copy(own: str) -> ReviewStore:
    """本番の回顧の DB を、このプロセスだけが開く場所に写して開く。"""
    REVIEW_COPIES.mkdir(parents=True, exist_ok=True)
    return ReviewStore(Path(shutil.copy2(DEFAULT_REVIEW_DB, REVIEW_COPIES / f"{own}.duckdb")))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", required=True, help="オッズの状態: 通知のとき・確定・通知のとき・券種なし")
    parser.add_argument("--copy", type=Path, required=True, help="その状態にそろえた元DB の写し")
    parser.add_argument("--part", default="1/1", help="レースを分けたうちのどれを動かすか（例 2/3。既定は全部）")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
