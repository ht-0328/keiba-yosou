"""1レースを予想して、全頭の順位・印・理由をまとめる。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from 共通 import card

from yosou.development_score import names as score_names
from yosou.form_aptitude_materials import MaterialAttachers
from yosou.review import ReviewStore
from yosou.shared.command import DEFAULT_DEVELOPMENT_ROOT
from yosou.shared.dataset import column_names as ids
from yosou.shared.feature import PredictionTiming
from yosou.shared.feature.group import WIN_ODDS
from yosou.shared.feature.odds import TOP3_RATE, WIN_RATE, MarketPlaces
from yosou.shared.place_value import PLACE_VALUE
from yosou.shared.repository import BracketBlendWeightsRepository, ComboBlendWeightsRepository
from yosou.shared.repository.speed_figure_repository import DEFAULT_FOLDER as FIGURE_CACHE
from yosou.shared.win_value import WIN_VALUE, WinValueBand
from yosou.shared.workflow import PROBABILITY, WIN_PROBABILITY, ExplainedPrediction, FormAptitudePrediction, TimingChooser
from yosou.shared.workflow.prediction_workflow import WIN_VALUE_MEMBER

from 今週の予想 import forecast_columns as columns
from 今週の予想.ability_handover import AbilityHandover
from 今週の予想.danger_finder import DangerFinder
from 今週の予想.danger_reasons import DangerReasons
from 今週の予想.forecast_tickets import ForecastTickets
from 今週の予想.high_payout_picker import HighPayoutPicker
from 今週の予想.ticket_rules import is_graded
from 今週の予想.danger_first import DangerFirst
from 今週の予想.stakes_combo_pick import StakesComboPick
from 今週の予想.stakes_forecast import SIGNS, SIGNS_ERROR, StakesForecast
from 今週の予想.stakes_sign_forecast import StakesSignForecast
from 今週の予想.estimated_styles import EstimatedStyles
from 今週の予想.forecast_inputs import ForecastInputs
from 今週の予想.forecast_version import FORECAST_VERSION
from 今週の予想.horse_evaluator import HorseEvaluator
from 今週の予想.filter_columns import MEMBER_SOURCES, member_column
from 今週の予想.mark_rule import OUT_MARK as DANGER_MARK
from 今週の予想.mark_rule import MarkRule
from 今週の予想.model_folders import DEFAULT_HIGH_PAYOUT_MODELS, DEFAULT_PUBLIC_RULE_MODELS, DEFAULT_UPSET_MODELS
from 今週の予想.public_rule_picker import PublicRulePicker
from 今週の予想.race_grader import RaceGrader
from 今週の予想.reverse_exacta_judge import LINE as REVERSE_LINE
from 今週の予想.reverse_exacta_judge import ReverseExactaJudge
from 今週の予想.story_attacher import StoryAttacher
from 今週の予想.invited_rates import InvitedRates
from 今週の予想.own_view_attacher import OwnViewAttacher
from 今週の予想.own_view_store import OwnViewStore
from 今週の予想.past_style_repository import JRA_VENUES, PastStyleRepository
from 今週の予想.unrated_entry_reader import UnratedEntryReader
from 今週の予想.unrated_rater import UnratedRater

#: 予想の結果の表の列 → この道具の列。
_RENAMES: dict[str, str] = {
    ids.HORSE_ID: columns.HORSE_ID, ids.HORSE_NO: columns.HORSE_NO, ids.HORSE_NAME: columns.HORSE_NAME,
    PROBABILITY: columns.PROBABILITY, WIN_ODDS: columns.WIN_ODDS, TOP3_RATE: columns.MARKET_TOP3, PLACE_VALUE: columns.PLACE_VALUE,
    WIN_PROBABILITY: columns.WIN_PROBABILITY, WIN_VALUE: columns.WIN_VALUE, ids.PLACE_ODDS_LOW: columns.PLACE_ODDS_LOW,
    ids.PLACE_ODDS_HIGH: columns.PLACE_ODDS_HIGH,
    **{WIN_VALUE_MEMBER.format(member=source): member_column(columns.WIN_VALUE, member) for source, member in MEMBER_SOURCES.items()},
}
#: 1頭の結果に入れる、表の列。
_HORSE_COLUMNS: tuple[str, ...] = (
    columns.RANK, columns.MARK, columns.MARK_REASON, columns.HORSE_NO, columns.HORSE_NAME, columns.HORSE_ID,
    columns.PROBABILITY, columns.WIN_ODDS, columns.PLACE_ODDS_LOW, columns.PLACE_ODDS_HIGH, columns.POPULARITY, columns.MARKET_TOP3,
    columns.PLACE_VALUE, columns.UPDOWN, columns.WIN_PROBABILITY, columns.WIN_VALUE, columns.MARKET_WIN, columns.AXIS, columns.UNRATED,
    *columns.DANGER_COLUMNS,
)
#: 予想の名前（画面に出す）。
MODEL_NAME = "近走と適性から3着以内を予想（3着以内と1着のモデル。危険な人気馬は 人気馬が4着以下になるかを予想）"


class RaceForecaster:
    """1レースを、予想「近走と適性から3着以内を予想」の学習済みモデルで予想し、全頭の順位・印・良い点と悪い点・総合をまとめる。

    時点は ``TimingChooser``（``yosou.shared.workflow``）が DB の情報から選ぶ（``timing`` を渡せばその時点）。予測は
    ``python -m yosou.form_aptitude_top3 predict`` と同じ ``FormAptitudePrediction``（``yosou.shared.workflow``）に、材料を作る部品
    ``MaterialAttachers``（``yosou.form_aptitude_materials``）を渡して行う（木曜は展開の予想の結果、前日は展開スコアも使う。当日に券種のオッズが無ければ
    券種オッズなしのモデル。3着以内のモデルと1着のモデルの両方で予測する）。
    前日・当日は、危険な人気馬（1レース1頭まで）を予想「人気馬が4着以下になるかを予想」で判定して、印を付ける前に消にする（``DangerFinder``）。
    当日は、全頭の予想が作った馬の力の材料を判定に渡して、同じ材料を作り直さない（``AbilityHandover``）。
    所属が招待で中央の過去走が無い馬（列 ``unrated``。``UnratedHorse``）は、モデルの確率の代わりに、過去の同じ種類（外国招待・地方招待）の招待馬の
    中央での初出走の成績で確率を出して印を付ける（``UnratedRater``・``InvitedRates``。印の理由に評価の文を足す）。オッズの無い木曜は評価できないので、
    印と買い目の候補から外す。
    ◎ は単勝 30倍以下の馬の中で単勝の期待値（1着になる確率 × 単勝オッズ）が1位の馬で、◎ の単勝の期待値が線（1.00）以上か未満か（``win_value_band``。
    買い方の決まりの条件。設計書「近走と適性から3着以内を予想」の 16 の 6。木曜は期待値が無いので無い）も出す。
    レースの目安として、期待度（◎ の単勝の期待値 0.90 未満は見送り、それ以外は S・A・B・C。人に見せるのはこれだけ）・的中率（◎ の単勝が当たる確率）・配当率（配当が中荒れ以上になる確率。
    荒れ具合の予想 ``upset_models``。S・A・B・C）を出す（``RaceGrader``。設計書「買うレースと買い目を決める」の 03 の 5）。
    印から、設計書「買うレースと買い目を決める」08 の 2 の買い目（全券種）を組み、締め切り前のオッズで組の確率とトリガミを付ける（``ForecastTickets``。
    結果の ``tickets``。木曜はオッズが無いので期待値とトリガミは付かない）。
    当日は、裏（1着が ○▲☆ のどれかで ◎ が2着か3着）が当たる確率を出し（``ReverseExactaJudge``。結果の ``reverse_exacta``）、線以上なら
    印の買い目に馬単の裏（○▲☆→◎）も足す。
    当日は、高配当の買い目（予想「高配当の組が当たるかを予想」の確率 × オッズが線以上の、高配当の線以上の組。``HighPayoutPicker``）も買い目に足し、
    その決まり（期待値の線・券種ごとの高配当の線・学習済みモデルを読めたか）を結果の ``high_payout`` に残す（当日でなければ None）。
    当日は、公開ルールの判定（1着の確率を直した ◎・期待値・相手・勝負か。``PublicRulePicker``）も結果の ``public_rule`` に残す（当日でなければ None。
    モデルの置き場所 ``public_rule_models`` が無ければ、判定しない旨と理由）。
    学習済みモデルの置き場所 ``high_payout_models`` が無ければ足さない（None を渡すと使わない）。
    各馬には近走の文（``StoryAttacher``。近5走の文・負けた走の敗因の候補・評価のことば。回顧の不利は ``review_store`` から）も付ける。
    各馬には見立て（オッズを見ない予想。木曜の時点のモデルの1着の確率と3着以内の確率。``OwnViewAttacher``。保存の場所は ``own_views``）も付ける。
    印の ○▲△ の順と 消 に使う（設計書「買うレースと買い目を決める」08 の 2）。
    結果には、入力の時刻の記録（``inputs``。各入力のいま見えているいちばん新しい発表時刻と、基準時刻。``ForecastInputs``）も入れる。
    基準時刻を入れた接続（``共通.as_of_view.AsOfView``）を渡すと、その時刻に見えていた値だけで予想する（道具 ``replay.py``）。
    ``models`` は学習済みのモデルの置き場所、``favorite_models`` は人気馬の予想の学習済みモデルの置き場所、``upset_models`` は荒れ具合の予想の
    学習済みモデルの置き場所。結果は JSON にできる辞書。
    """

    def __init__(self, models: Path, favorite_models: Path, figure_cache: Path = FIGURE_CACHE,
                 development_root: Path = DEFAULT_DEVELOPMENT_ROOT, review_store: ReviewStore | None = None,
                 upset_models: Path = DEFAULT_UPSET_MODELS, high_payout_models: Path | None = DEFAULT_HIGH_PAYOUT_MODELS,
                 public_rule_models: Path | None = DEFAULT_PUBLIC_RULE_MODELS, own_views: OwnViewStore | None = None) -> None:
        self._models = Path(models)
        self._dangers = DangerFinder(favorite_models, figure_cache)
        self._handover = AbilityHandover()
        self._development_root = Path(development_root)
        self._prediction = FormAptitudePrediction(self._models, self._materials_of, figure_cache)
        self._chooser = TimingChooser()
        self._marks = MarkRule()
        self._evaluator = HorseEvaluator()
        self._band = WinValueBand()
        self._grader = RaceGrader(upset_models)
        self._tickets = ForecastTickets(ComboBlendWeightsRepository(self._models).load(), BracketBlendWeightsRepository(self._models).load(),
                                        HighPayoutPicker.load(high_payout_models))
        self._reverse = ReverseExactaJudge.load(self._models)
        self._public = PublicRulePicker.load(public_rule_models)
        self._danger_reasons = DangerReasons()
        self._unrated = UnratedEntryReader()
        self._invited: tuple[duckdb.DuckDBPyConnection, InvitedRates] | None = None
        self._stories = StoryAttacher(review_store)
        self._materials: MaterialAttachers | None = None
        self._own = OwnViewAttacher(lambda con, race_id: self._prediction.run(con, race_id, PredictionTiming.THURSDAY), own_views or OwnViewStore())

    def forecast(self, con: duckdb.DuckDBPyConnection, race_id: str,
                 timing: PredictionTiming | None = None) -> dict[str, Any]:
        header = card.race_header(con, race_id)
        if header["コース"].startswith("障害"):
            raise ValueError("障害レースは予想の対象外です（モデルは平地のレースで学んでいる）")
        choice = self._chooser.choose(con, race_id)
        chosen = timing or choice.timing
        reason = choice.reason if timing is None else f"{chosen.label}のモデル（指定）"
        explained = self._prediction.explain(con, race_id, chosen)
        rater = UnratedRater(self._invited_rates(con))
        dangers = self._dangers.find(con, race_id, chosen, self._handover.table(explained))
        horses, marked = self._horses(explained, dangers, self._unrated.read(con, race_id),
                                      lambda table: rater.rate(table, header["日付"]))
        self._stories.attach(con, horses, date.fromisoformat(header["日付"]))
        self._attach_own_view(horses, self._own.view(con, race_id, chosen, explained.table))
        self._attach_styles(horses, EstimatedStyles().of(PastStyleRepository(con, JRA_VENUES).read(race_id)))
        band = self._win_value_band(horses)
        grades = self._grader.grade(con, race_id, chosen, horses)
        odds_known = chosen is not PredictionTiming.THURSDAY
        race_day = chosen is PredictionTiming.RACE_DAY
        graded = is_graded(header)
        reverse = self._reverse.probability(marked) if race_day else None
        table = marked.assign(**{columns.TRIO_UPSET: grades.trio_upset, columns.REVERSE_EXACTA: self._reverse.buys(reverse)})
        forecast = {
            "version": FORECAST_VERSION, "rid": race_id, "title": card.header_title(header), "header": header, "model": MODEL_NAME,
            "timing": chosen.label, "timing_reason": reason, "pool_free": explained.pool_free,
            columns.WIN_VALUE_BAND: band, **grades.as_dict(), "odds_known": odds_known,
            "made_at": datetime.now().isoformat(timespec="seconds"), "horses": horses,
            "tickets": self._tickets.build(con, race_id, table, band, odds_known, race_day, graded=graded),
            columns.REVERSE_EXACTA: None if reverse is None else {"probability": reverse, "line": REVERSE_LINE, "buys": self._reverse.buys(reverse)},
            columns.HIGH_PAYOUT: self._tickets.high_payout_conditions() if race_day else None,
            columns.PUBLIC_RULE: self._public.judge(con, race_id, marked) if race_day else None,
            "pace": self._pace(race_id),
            "inputs": ForecastInputs().of(con, race_id),
        }
        if race_day and graded:
            forecast["stakes_forecast"] = StakesForecast().build(con, forecast, DangerFirst.of(forecast).dangers)
            # 型を持つ重賞は、その重賞の型で補正した順位に差し替える（型の無い重賞は、前走の経路で補正した順位のまま）。
            signed = self._signed(con, forecast)
            if signed is not None:
                forecast["stakes_forecast"] = signed.pop("rows")
                forecast[SIGNS] = signed
        return self._with_stakes_chosen(forecast)

    @staticmethod
    def _signed(con: duckdb.DuckDBPyConnection, forecast: dict[str, Any]) -> dict[str, Any] | None:
        """重賞の型で補正した順位（型の無い重賞は None）。失敗しても重賞の予想は止めず、前走の経路の順位のまま出す
        （発走前の通知は1回きりで、やり直す時間が無い）。失敗は隠さず、予想の結果の ``SIGNS_ERROR`` に残して通知の1行に出す。"""
        try:
            return StakesSignForecast().build(con, forecast)
        except Exception as error:  # noqa: BLE001  どの失敗でも、予想そのものは出す
            forecast[SIGNS_ERROR] = f"{type(error).__name__}: {error}"
            return None

    @staticmethod
    def _with_stakes_chosen(forecast: dict[str, Any]) -> dict[str, Any]:
        """平地重賞の買い目を、候補から選んだ組と、消 の馬を含むので飛ばした組だけにする。"""
        chosen = StakesComboPick.of(forecast, DangerFirst.of(forecast).dangers)
        return {**forecast, "tickets": chosen.kept(forecast["tickets"])} if chosen.graded else forecast

    def _pace(self, race_id: str) -> dict[str, float] | None:
        """予想のペースの確率（展開スコアを足した時点だけ。回顧の表2「予想のペース」に残す）。無ければ None。"""
        scores = self._materials.last_scores(race_id) if self._materials is not None else None
        if scores is None or scores.empty:
            return None
        first = scores.iloc[0]
        return {"high": _plain(first.get(score_names.HIGH)), "even": _plain(first.get(score_names.EVEN)), "slow": _plain(first.get(score_names.SLOW))}

    @staticmethod
    def _attach_own_view(horses: list[dict[str, Any]], view: dict[int, tuple[float, float]]) -> None:
        """各馬に見立ての1着の確率と3着以内の確率を付ける（見立ての無い馬は None）。"""
        for horse in horses:
            win, top3 = view.get(horse[columns.HORSE_NO], (None, None)) if horse.get(columns.HORSE_NO) is not None else (None, None)
            horse[columns.OWN_WIN_PROBABILITY], horse[columns.OWN_PROBABILITY] = win, top3

    @staticmethod
    def _attach_styles(horses: list[dict[str, Any]], styles: dict[int, str]) -> None:
        """各馬に推定脚質（逃げ・先行・差し・追込。過去走の無い馬と、枠順のまだ無い馬は None）を付ける。型の買い目の展開の見送りに使う。"""
        for horse in horses:
            horse[columns.STYLE] = styles.get(horse[columns.HORSE_NO]) if horse.get(columns.HORSE_NO) is not None else None

    def _win_value_band(self, horses: list[dict[str, Any]]) -> str | None:
        """◎ の単勝の期待値が線（1.00）以上か未満か。期待値が無ければ（木曜・1着のモデルが無い）None。"""
        tops = [horse for horse in horses if horse[columns.MARK] == "◎"]
        return self._band.of(tops[0].get(columns.WIN_VALUE)) if tops else None

    def _invited_rates(self, con: duckdb.DuckDBPyConnection) -> InvitedRates:
        """招待馬の評価の部品（DB の接続ごとに1つ作り、同じ接続の間は使い回す。最初の評価のときに DB を1回だけ読む）。"""
        if self._invited is None or self._invited[0] is not con:
            self._invited = (con, InvitedRates(con))
        return self._invited[1]

    def _horses(self, explained: ExplainedPrediction, dangers: pd.DataFrame, unrated: pd.Series,
                rate: Callable[[pd.DataFrame], pd.DataFrame]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
        """全頭の結果（3着以内の確率の高い順）と、印を付けた表（買い目を組むのに使う）。``dangers`` は人気馬の危険の判定（``DangerFinder``。木曜は空）、
        ``unrated`` は馬ID → 評価できない馬か（``UnratedEntryReader``）、``rate`` は評価できない馬の確率を置き換える関数（``UnratedRater.rate``）。"""
        table = explained.table.rename(columns=_RENAMES)
        table = table[[column for column in _RENAMES.values() if column in table.columns]]
        table = table.assign(**{"_row": table.index, columns.HORSE_ID: table[columns.HORSE_ID].astype(str)})
        if columns.WIN_ODDS in table.columns:
            table[columns.MARKET_WIN] = self._market_win(table[columns.WIN_ODDS])
        dangers = dangers.assign(**{columns.HORSE_ID: dangers[columns.HORSE_ID].astype(str)})
        table = table.merge(dangers, on=columns.HORSE_ID, how="left").set_index(table.index)
        table[columns.UNRATED] = table[columns.HORSE_ID].map(unrated).fillna(False).astype(bool)
        marked = self._marks.assign(rate(table))
        noted = marked.index[marked[columns.INVITED_NOTE].notna()]
        for index in noted:
            # 評価の文を足すのは招待馬を評価したレースだけ（文字列の列どうしの足し算は、空の列で型が合わずに落ちるので1頭ずつ足す）
            marked.loc[index, columns.MARK_REASON] = f"{marked.loc[index, columns.MARK_REASON]}。{marked.loc[index, columns.INVITED_NOTE]}"
        horses = []
        for index, horse in marked.iterrows():
            row = horse["_row"]
            if horse[columns.MARK] == DANGER_MARK:
                reasons = self._danger_reasons.of(explained.features.loc[row])
                if reasons:
                    marked.loc[index, columns.MARK_REASON] = horse[columns.MARK_REASON] + "。理由: " + "・".join(reasons)
                    horse = marked.loc[index]
            contributions = explained.contributions.loc[row]
            if pd.notna(horse.get(columns.INVITED_NOTE)):
                # 確率を招待馬の成績で置き換えた馬は、モデルの寄与（材料の空いた相手関係・近走など）を良い点・悪い点にしない
                contributions = contributions * 0.0
            evaluation = self._evaluator.evaluate(horse, explained.features.loc[row], contributions)
            horses.append({**{column: _plain(horse.get(column)) for column in _HORSE_COLUMNS}, **evaluation})
        return horses, marked

    def _market_win(self, win_odds: pd.Series) -> pd.Series:
        """オッズから見た勝率（市場の見立て。組の期待値の「1着の比」の分母）。印の成績と同じ部品で出す。"""
        entries = pd.DataFrame({"race_id": "race", "win_odds": win_odds}, index=win_odds.index)
        return MarketPlaces().of(entries)[WIN_RATE]

    def _materials_of(self, con: duckdb.DuckDBPyConnection) -> MaterialAttachers:
        """予測のたびに、材料を作る部品を1つ作る（``FormAptitudePrediction`` に渡す）。予想のペース（``_pace``）を読むために、最後に作ったものを覚えておく。"""
        self._materials = MaterialAttachers(con, self._development_root)
        return self._materials


def _plain(value: Any) -> Any:
    """numpy の数を Python の数にし、欠損値は None にする（JSON のため）。"""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and pd.isna(value):
        return None
    return value
