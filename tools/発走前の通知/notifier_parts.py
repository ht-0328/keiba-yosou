"""1日の流れ（DayNotifier）に差し込む部品の組。中央（jvdata-store と今週の予想）か、地方（nvdata-store と地方の予想モデル）。"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from 共通 import db

from yosou.review import ReviewStore

from 今週の予想.forecast_store import ForecastStore
from 今週の予想.own_view_store import OwnViewStore
from 今週の予想.wallet import Wallet
from 今週の予想.win5_planner import Win5Planner
from 今週の予想.win5_record_store import Win5RecordStore

from 発走前の通知.background_program import BackgroundProgram
from 発走前の通知.banei_forecast_runner import BaneiForecastRunner
from 発走前の通知.banei_forecast_store import BaneiForecastStore
from 発走前の通知.banei_race_message import BaneiRaceMessage
from 発走前の通知.banei_trifecta import BaneiTrifecta
from 発走前の通知.database_snapshot import DatabaseSnapshot
from 発走前の通知.day_notifier_protocols import DayResults, Fetcher, Message, OddsWatch, Prepared, Runner, SavedAt, Schedule, Win5
from 発走前の通知.figure_cache_copy import FigureCacheCopy
from 発走前の通知.folders import FACTS_CACHE_FOLDER, WIN5_LOG_NAME, WIN5_PROGRAM
from 発走前の通知.forecast_runner import ForecastRunner
from 発走前の通知.jra_day_results import JraDayResults
from 発走前の通知.local4_day_results import Local4DayResults
from 発走前の通知.local4_message import Local4Message
from 発走前の通知.local4_runner import Local4Runner
from 発走前の通知.local4_saved_at import Local4SavedAt
from 発走前の通知.local4_store import Local4Store
from 発走前の通知.local_day_results import LocalDayResults
from 発走前の通知.local_forecast_runner import LocalForecastRunner
from 発走前の通知.local_forecast_store import LocalForecastStore
from 発走前の通知.local_race_message import LocalRaceMessage
from 発走前の通知.local_race_schedule import LocalRaceSchedule
from 発走前の通知.notice_record_store import NoticeRecordStore
from 発走前の通知.notify_settings import DEFAULT_MINUTES_BEFORE
from 発走前の通知.odds_snapshot_fetcher import OddsSnapshotFetcher
from 発走前の通知.odds_snapshot_watch import OddsSnapshotWatch
from 発走前の通知.odds_snapshots import OddsSnapshots
from 発走前の通知.race_message import RaceMessage
from 発走前の通知.race_schedule import RaceSchedule
from 発走前の通知.race_styles import RaceStyles
from 発走前の通知.store_fetcher import StoreFetcher
from 発走前の通知.track_tendencies import TrackTendencies
from 発走前の通知.venue_routed_message import VenueRoutedMessage
from 発走前の通知.venue_routed_runner import VenueRoutedRunner
from 発走前の通知.venue_routed_store import VenueRoutedStore
from 発走前の通知.win5_job import Win5Job
from 発走前の通知.win5_message import Win5Message
from 発走前の通知.win5_schedule import Win5Schedule


@dataclass(frozen=True)
class NotifierParts:
    schedule: Schedule
    fetcher: Fetcher
    runner: Runner
    message: Message
    store: SavedAt
    #: WIN5 の段（中央だけ。地方は None）。
    win5: Win5 | None = None
    #: その日の成績（最後のレースのあとと、朝のさかのぼりで投稿する）。
    results: DayResults | None = None
    #: 朝の準備で作る見立てがあるかを答えるもの（中央だけ。通知の合間に、見立ての残ったレースを先に予想しておくのに使う。地方は None）。
    prepared: Prepared | None = None
    #: 発走の 30 分前・20 分前のオッズを残す見張り（中央だけ。地方は None）。
    odds_watch: OddsWatch | None = None

    @classmethod
    def jra(cls, minutes_before: int = DEFAULT_MINUTES_BEFORE) -> NotifierParts:
        """中央: 今週の出馬表のレース一覧、jvstore、forecast.py（事実表の写しを使う）、馬場の傾向とレースの型と型ごとの印・買い目の文と表の画像（と全頭の予想根拠）、
        今週の予想の保存。WIN5 の段（``Win5Job``。元DB の写しで WIN5 の予想を裏で動かす）と、その日の成績（``JraDayResults``。道具「その日の結果」と同じ表）と、
        見立ての保存（``OwnViewStore``。通知の合間の準備が、見立ての無いレースを選ぶのに使う）も付ける。
        通知の文を作る段とその日の成績は、同じ通知の記録（``NoticeRecordStore``）を使う（通知した判断を保存し、成績はそれを精算する）。
        発走の 30 分前・20 分前のオッズを残す見張り（``OddsSnapshotWatch``）も付ける。通知の取り込みとは JV-Link を使う順番（``link``）を分け合い、
        通知の取り込み（発走の ``minutes_before`` 分前）の前後には始めない。"""
        store = ForecastStore()
        schedule = RaceSchedule()
        records = NoticeRecordStore()
        message = RaceMessage(store, schedule=schedule, tendencies=TrackTendencies(default=db.JRA), styles=RaceStyles(), records=records)
        link = RLock()
        fetcher = StoreFetcher(link=link)
        snapshots = OddsSnapshots(OddsSnapshotFetcher(link=link), notice_minutes=minutes_before)
        return cls(schedule=schedule, fetcher=fetcher, runner=ForecastRunner(facts_cache=FACTS_CACHE_FOLDER), message=message, store=store,
                   win5=cls.win5_job(store, fetcher), results=JraDayResults(store, records=records), prepared=OwnViewStore(),
                   odds_watch=OddsSnapshotWatch(snapshots))

    @staticmethod
    def win5_job(store: ForecastStore, fetcher: StoreFetcher) -> Win5Job:
        """中央の WIN5 の段: 元DB の WIN5 と発走時刻、jvstore（0B51 と対象レースのオッズ）、元DB の写し、裏で動かす WIN5 の予想
        （予想のパッケージの predict）、WIN5 の文（財布の判断は買う計画と同じ ``Win5Planner``）。"""
        records = Win5RecordStore.beside(store)
        return Win5Job(schedule=Win5Schedule(), fetcher=fetcher, snapshot=DatabaseSnapshot(), figures=FigureCacheCopy(),
                       predictor=BackgroundProgram(program=WIN5_PROGRAM, log_name=WIN5_LOG_NAME),
                       message=Win5Message(records, Win5Planner(Wallet(ReviewStore()))), records=records)

    @classmethod
    def local(cls) -> NotifierParts:
        """地方: 地方の元DB のレース一覧、nvstore、地方の予想（predict と荒れ具合と直前の買い目。朝に事実表の写しを作り、予想はそれを使う）、
        馬場の傾向と印と買い目の文と表の画像、予想の JSON の保存。発走前に、そのレースの時系列オッズ（直前の買い目の材料）も取る。
        ばんえい（帯広）のレースも同じ一覧に入れ、予想・文・保存先だけを道具「ばんえいの予想」のものに振り分ける（取り込みは地方と同じ nvstore）。
        その日の成績は、勝負のレースの買い目（直前の買い目）の成績（``LocalDayResults``。その日と通算）。
        4対象（ばんえい・交流重賞・高知ファイナル・南関東）のレースは、研究「地方の4対象の予想」の決めた方式の判断を、これまでの予想と同時に作り
        （``Local4Runner``。朝にその準備もする）、通知の文をその判断のものに差し替える（``Local4Message``）。これまでの予想は記録に残すだけになる
        （ばんえいの予想の3連単の推奨買目だけは、4対象の通知に添える。``BaneiTrifecta``）。
        その日の成績には、4対象の通知した買い目の成績を足す（``Local4DayResults``）。"""
        store = LocalForecastStore()
        local4 = Local4Store()
        schedule = LocalRaceSchedule(banei=True)
        banei_store = BaneiForecastStore()
        message = LocalRaceMessage(store, schedule,
                                   tendencies=TrackTendencies(default=db.LOCAL), styles=RaceStyles.local())
        return cls(schedule=schedule, fetcher=StoreFetcher.local(history=store.odds_history_path),
                   runner=Local4Runner(VenueRoutedRunner(LocalForecastRunner(store=store, facts_cache=FACTS_CACHE_FOLDER), BaneiForecastRunner(store=banei_store)),
                                       store=local4),
                   message=Local4Message(VenueRoutedMessage(message, BaneiRaceMessage(banei_store)), local4, styles=RaceStyles.local(),
                                         trifecta=BaneiTrifecta(banei_store)),
                   store=Local4SavedAt(VenueRoutedStore(store, banei_store), local4),
                   results=Local4DayResults(LocalDayResults(), store=local4))
