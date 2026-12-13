"""predict: 1レースの人気馬を予測する。"""

from __future__ import annotations

import argparse

import duckdb

from 共通 import db, race
from 共通.render import Table

from yosou.shared.command import CommonArguments, FigureCacheArgument, PredictionTable
from yosou.shared.dataset import OddsInput, OddsResolver, PopularityApplier, PopularityInput
from yosou.shared.feature import PredictionTiming
from yosou.shared.feature.group import POPULARITY_RANK
from yosou.shared.repository import AnnouncedOddsRepository
from yosou.shared.workflow import SegmentedPrediction

from ..danger import BASE_OUT, DANGER, IS_DANGER, DangerJudge
from ..dataset import FAVORITE_BAND, dataset_builder_at
from ..repository import DangerThresholdRepository
from ..workflow import PROBABILITY, SEGMENTS, TIMING_CHOICES, PredictionWorkflow
from .yosou_name import YOSOU_NAME


class PredictCommand:
    """``predict``: 1レースの人気馬ごとの「4着以下になる確率」を出す。"""

    def add_parser(self, subparsers: argparse._SubParsersAction) -> None:
        parser = subparsers.add_parser(
            "predict", help="1レースの人気馬ごとの「4着以下になる確率」を出す", allow_abbrev=False,
        )
        parser.add_argument("rid", nargs="?", help="レースの rid（16桁）")
        parser.add_argument("--date", help="開催日 YYYY-MM-DD（rid を省くとき）")
        parser.add_argument("--venue", help="競馬場の名前かコード（rid を省くとき）")
        parser.add_argument("--race", type=int, help="レース番号（rid を省くとき）")
        parser.add_argument(
            "--timing", type=PredictionTiming.parse, required=True,
            help=f"予測する時点: {TIMING_CHOICES}（木曜は、馬番も人気も決まっていないので出せない）",
        )
        parser.add_argument(
            "--pops", nargs="*", default=None, metavar="馬番:人気",
            help="利用者が見た単勝人気（例: --pops 3:1 7:2 や --pops 3:1,7:2）。"
                 "省略すると、締め切り前のオッズか、元DB の単勝人気（終わったレースの確定単勝人気）を使う",
        )
        parser.add_argument(
            "--odds", nargs="*", default=None, metavar="馬番:オッズ",
            help="利用者が見た単勝オッズを全頭ぶん（例: --odds 3:2.4 7:5.1 …）。--pops を省くと、このオッズの小さい順を人気にする。"
                 "省略すると、締め切り前のオッズか、元DB の単勝オッズ（終わったレースの確定オッズ）を使う",
        )
        FigureCacheArgument().add_to(parser)
        CommonArguments(YOSOU_NAME).add_to(parser)
        parser.set_defaults(handler=self.run)

    def run(self, args: argparse.Namespace) -> list[Table]:
        with db.open_db(args.db) as con:
            race_id = self._race_id(args, con)
            odds_repository = AnnouncedOddsRepository(con)
            workflow = PredictionWorkflow(
                dataset_builder_at(con, args.timing, args.figure_cache), SegmentedPrediction(SEGMENTS, args.models),
                PopularityApplier(odds_repository), OddsResolver(odds_repository), self._judges(args),
            )
            prediction = workflow.run(race_id, args.timing, self._given_popularity(args), self._given_odds(args))
        extra = [POPULARITY_RANK, FAVORITE_BAND, BASE_OUT, DANGER, IS_DANGER]
        table = PredictionTable(prediction, args.timing, PROBABILITY, extra)
        return [table.table()]

    def _given_popularity(self, args: argparse.Namespace) -> PopularityInput | None:
        """``--pops`` で渡された人気。渡されなければ None。"""
        if not args.pops:
            return None
        return PopularityInput.of(args.pops)

    def _given_odds(self, args: argparse.Namespace) -> OddsInput | None:
        """``--odds`` で渡されたオッズ。渡されなければ None。"""
        if not args.odds:
            return None
        return OddsInput.of(args.odds)

    def _judges(self, args: argparse.Namespace) -> dict[PredictionTiming, DangerJudge]:
        """学習のときに保存した、時点ごとの危険の判定の線。無ければ（前の版で学習したモデル）危険と判定しない。"""
        return {timing: DangerJudge(lines) for timing, lines in DangerThresholdRepository(args.models).load().items()}

    def _race_id(self, args: argparse.Namespace, con: duckdb.DuckDBPyConnection) -> str:
        """rid か、開催日・競馬場・レース番号から、レースの rid を決める（ほかの道具と同じ指定のしかた）。"""
        if args.rid:
            return args.rid
        if not (args.date and args.venue and args.race):
            raise ValueError("rid か、--date --venue --race の3つを指定してください")
        return race.resolve_rid(con, args.date, args.venue, args.race)
