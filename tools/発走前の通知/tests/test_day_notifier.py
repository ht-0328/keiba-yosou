"""DayNotifier（1日の流れ）のテスト。取り込み・予想・投稿・時計は全部差し替える。値は架空。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from 今週の予想.forecast_store import ForecastStore
from 今週の予想.tests.test_forecast_store import sample_forecast

from 発走前の通知.day_notifier import DayNotifier
from 発走前の通知.posted_results import PostedResults
from 発走前の通知.race_notice import RaceNotice
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.win5_slot import Win5Slot

DAY = "2025-04-19"
RACE1 = ScheduledRace("2025041905010101", "東京", 1, "", datetime(2025, 4, 19, 10, 0))
RACE2 = ScheduledRace("2025041905010102", "東京", 2, "", datetime(2025, 4, 19, 10, 30))
#: 元DB が使用中のときの失敗の文（別プロセスの予想の出力の最後の行と同じ形）。
LOCKED = "予想に失敗しました:\nBlockingIOError: DB を別の画面（取得の道具など）で使用中です。終わってから実行してください。"


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start
        self.naps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.naps.append(seconds)
        self.now += timedelta(seconds=seconds)


class _Schedule:
    """``locked`` 番目の読み出しは元DB が使用中（BlockingIOError）。"""

    def __init__(self, races: list[ScheduledRace], locked: tuple[int, ...] = ()) -> None:
        self.races = races
        self._locked = set(locked)
        self.reads = 0

    def read(self, day: str) -> list[ScheduledRace]:
        self.reads += 1
        if self.reads in self._locked:
            raise BlockingIOError("DB を別の画面（取得の道具など）で使用中です。終わってから実行してください。")
        return list(self.races)


class _Fetcher:
    def __init__(self, calls: list[str], fail: str = "") -> None:
        self._calls = calls
        self._fail = fail

    def sync(self) -> None:
        self._record("sync")

    def fetch_day(self, day: str) -> None:
        self._record(f"fetch_day {day}")

    def fetch_race(self, day: str, rid: str) -> None:
        self._record(f"fetch_race {rid}")

    def _record(self, call: str) -> None:
        self._calls.append(call)
        if call.startswith(self._fail or "\0"):
            raise RuntimeError(f"{call} に失敗")


class _Runner:
    """予想したことにして、結果を保存する（作った時刻を進める）。``fail`` のレースは失敗、``silent`` のレースは結果を作らない。
    ``locked`` 回は元DB が使用中の文で失敗する。"""

    def __init__(self, store: ForecastStore, calls: list[str], fail: str = "", silent: str = "", locked: int = 0) -> None:
        self._store = store
        self._calls = calls
        self._fail = fail
        self._silent = silent
        self._locked = locked
        self._count = 0

    def run_day(self, day: str, until: datetime | None = None) -> None:
        self._calls.append(f"run_day {day}" + (f" {until:%H:%M}" if until is not None else ""))

    def run_race(self, rid: str, day: str) -> None:
        self._calls.append(f"run_race {rid}")
        if self._locked > 0:
            self._locked -= 1
            raise RuntimeError(LOCKED)
        if rid == self._fail:
            raise RuntimeError("予想できません")
        if rid == self._silent:
            return
        self._count += 1
        self._store.save({**sample_forecast(rid), "made_at": f"2025-04-19T10:00:{self._count:02d}"})

    def log_path(self, day: str) -> Path:
        return Path(f"{day}.log")


class _Views:
    """見立てのあるレースの rid の集まり（通知の合間の準備が、先に予想するレースを選ぶのに使う）。"""

    def __init__(self, saved: set[str]) -> None:
        self._saved = saved

    def exists(self, race_id: str) -> bool:
        return race_id in self._saved


class _Message:
    def build(self, rid: str) -> RaceNotice:
        return RaceNotice(f"文 {rid}")


class _Poster:
    def __init__(self) -> None:
        self.posts: list[str] = []

    def post(self, text: str, attachment=None) -> None:
        self.posts.append(text)


class _Win5:
    """WIN5 の段の代わり。``start`` で裏の予想を始めたことにし、時計が ``done_at`` を過ぎたら終わったことにする。
    どの時刻に何をしたかを ``calls`` に残す（レースの通知が WIN5 を待っていないかを確かめるため）。"""

    def __init__(self, slot: Win5Slot | None, calls: list[str], clock: _Clock, *, done_at: datetime | None = None,
                 fail_start: bool = False) -> None:
        self._slot = slot
        self._calls = calls
        self._clock = clock
        self._done_at = done_at
        self._fail_start = fail_start

    def slot(self, day: str) -> Win5Slot | None:
        return self._slot

    def start(self, slot: Win5Slot) -> None:
        if self._fail_start:
            raise RuntimeError("WIN5 の取り込みに失敗")
        self._calls.append(f"win5 start {self._clock.now:%H:%M}")

    def finished(self) -> bool:
        return self._done_at is not None and self._clock.now >= self._done_at

    def build(self, slot: Win5Slot) -> RaceNotice:
        self._calls.append(f"win5 post {self._clock.now:%H:%M:%S}")
        return RaceNotice("文 WIN5")

    def cancel(self) -> None:
        self._calls.append(f"win5 cancel {self._clock.now:%H:%M}")


class _AutoBuy:
    """自動購入の見張りの代わり。始めた開催日を ``calls`` に残す。``fail`` なら始められない。"""

    def __init__(self, calls: list[str], fail: bool = False) -> None:
        self._calls = calls
        self._fail = fail

    def start(self, day: str) -> None:
        if self._fail:
            raise FileNotFoundError("uv が見つかりません")
        self._calls.append(f"auto_buy {day}")


class _OddsWatch:
    """オッズの記録の見張りの代わり。始めた・止めたを ``calls`` に残し、渡された一覧の見方を覚える。``fail`` なら始められない。"""

    def __init__(self, calls: list[str], fail: bool = False) -> None:
        self._calls = calls
        self._fail = fail
        self.races = None

    def start(self, races) -> None:
        if self._fail:
            raise RuntimeError("糸を作れません")
        self.races = races
        self._calls.append("odds_watch 始める")

    def stop(self) -> None:
        self._calls.append("odds_watch 止める")


class _TimedFetcher(_Fetcher):
    """そのレースの取り込みを始めた時刻も残す。"""

    def __init__(self, calls: list[str], clock: _Clock) -> None:
        super().__init__(calls)
        self._clock = clock

    def fetch_race(self, day: str, rid: str) -> None:
        self._calls.append(f"fetch_race {rid} {self._clock.now:%H:%M}")


#: 1レース目が 10:35 発走の WIN5（25分前の 10:10 に始める）。
WIN5_SLOT = Win5Slot(DAY, ("2025041905010110", "2025041908010110", "2025041903010111", "2025041905010111", "2025041908010111"),
                     (datetime(2025, 4, 19, 10, 35),) + (None,) * 4)


def _notifier(tmp_path: Path, clock: _Clock, races: list[ScheduledRace], calls: list[str], poster: _Poster, *,
              fetch_fail: str = "", run_fail: str = "", run_silent: str = "", run_locked: int = 0,
              schedule_locked: tuple[int, ...] = (), win5: _Win5 | None = None, prepared: _Views | None = None,
              auto_buy: _AutoBuy | None = None, odds_watch: _OddsWatch | None = None) -> DayNotifier:
    store = ForecastStore(tmp_path)
    return DayNotifier(minutes_before=10, schedule=_Schedule(races, schedule_locked), fetcher=_Fetcher(calls, fetch_fail),
                       runner=_Runner(store, calls, run_fail, run_silent, run_locked), message=_Message(), poster=poster, store=store,
                       now=lambda: clock.now, sleep=clock.sleep, log=lambda _: None, win5=win5, win5_minutes=25, prepared=prepared,
                       auto_buy=auto_buy, odds_watch=odds_watch)


def test_朝の準備のあと発走10分前ごとに取り込んで予想して投稿する(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 40)), [], _Poster()
    assert _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster).run(DAY) == 0
    # 朝の全レースの予想は、最初のレース（10:00 発走）の取り込み 9:50 の 4分前（9:46）で打ち切る
    assert calls == ["sync", f"fetch_day {DAY}", f"run_day {DAY} 09:46", f"fetch_race {RACE1.rid}", f"run_race {RACE1.rid}",
                     f"fetch_race {RACE2.rid}", f"run_race {RACE2.rid}"]
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]
    # 9:40 → 9:50 は 5分ずつ2回、10:20 までは 5分ずつ6回
    assert clock.naps == [300.0] * 8


def test_最初に通知するレースの取り込みの4分前を過ぎて起動したら_全レースの予想は飛ばして通知する(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 47)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster).run(DAY)
    assert [call for call in calls if call.startswith("run_day")] == []
    assert calls[:3] == ["sync", f"fetch_day {DAY}", f"fetch_race {RACE1.rid}"]
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]


def test_見立ての無いレースは_通知の合間に先に予想しておく(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 47)), [], _Poster()
    late = ScheduledRace("2025041905010103", "東京", 3, "", datetime(2025, 4, 19, 11, 0))
    _notifier(tmp_path, clock, [RACE1, RACE2, late], calls, poster, prepared=_Views({RACE2.rid})).run(DAY)
    # 9:47 は 1R の取り込み（9:50）まで4分を切っているので、先の予想は始めない。1R の通知のあと、2R の取り込み（10:20）までの間に、
    # 見立ての無い 3R を先に予想する（2R は見立てがあるので予想しない。1回試したレースはくり返さない）
    assert calls == ["sync", f"fetch_day {DAY}", f"fetch_race {RACE1.rid}", f"run_race {RACE1.rid}", f"run_race {late.rid}",
                     f"fetch_race {RACE2.rid}", f"run_race {RACE2.rid}", f"fetch_race {late.rid}", f"run_race {late.rid}"]
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}", f"文 {late.rid}"]


def test_裏でWIN5を予想している間は_先の予想を始めない(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 10, 10)), [], _Poster()
    race = ScheduledRace("2025041905010110", "東京", 10, "", datetime(2025, 4, 19, 10, 35))
    late = ScheduledRace("2025041905010111", "東京", 11, "", datetime(2025, 4, 19, 11, 30))
    win5 = _Win5(WIN5_SLOT, calls, clock, done_at=datetime(2025, 4, 19, 10, 30))
    _notifier(tmp_path, clock, [race, late], calls, poster, win5=win5, prepared=_Views(set())).run(DAY, prepare=False)
    # WIN5 の予想は 10:10〜10:30。10R の取り込み（10:25）までの 15分は空いているが、WIN5 を予想している間なので先の予想を始めない。
    # WIN5 を投稿したあとの空き時間に、見立ての無い 11R を先に予想する
    posted = next(index for index, call in enumerate(calls) if call.startswith("win5 post"))
    assert calls[:posted] == ["win5 start 10:10", f"fetch_race {race.rid}", f"run_race {race.rid}"]
    assert calls[posted + 1:] == [f"run_race {late.rid}", f"fetch_race {late.rid}", f"run_race {late.rid}"]
    assert poster.posts == [f"文 {race.rid}", "文 WIN5", f"文 {late.rid}"]


def test_発走が近くて通知しないレースは_全レースの予想の打ち切りの時刻に数えない(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 59)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster).run(DAY)
    # 10:00 発走の 1R は通知しないので、打ち切りは 2R（10:30 発走）の取り込み 10:20 の 4分前
    assert f"run_day {DAY} 10:16" in calls
    assert poster.posts == [f"文 {RACE2.rid}"]


def test_遅れて起動したら待たずに通知し_発走が近いレースは飛ばす(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 59)), [], _Poster()
    late = ScheduledRace("2025041905010103", "東京", 3, "", datetime(2025, 4, 19, 10, 5))
    _notifier(tmp_path, clock, [RACE1, late, RACE2], calls, poster).run(DAY, prepare=False)
    assert calls == [f"fetch_race {late.rid}", f"run_race {late.rid}", f"fetch_race {RACE2.rid}", f"run_race {RACE2.rid}"]
    assert poster.posts[0] == f"文 {late.rid}"
    # 遅れていた 3R はすぐ通知し、2R（10:30）の 10 分前（10:20）までは 5分ずつ待つ
    assert clock.naps == [300.0] * 4 + [60.0]


def test_レースが無ければ何も投稿せず1(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 8, 30)), [], _Poster()
    assert _notifier(tmp_path, clock, [], calls, poster).run(DAY) == 1
    assert calls == ["sync"]
    assert poster.posts == []


def test_レースのある日は_朝の準備の前に自動購入の見張りを始める(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 40)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1], calls, poster, auto_buy=_AutoBuy(calls)).run(DAY)
    assert calls[:3] == ["sync", f"auto_buy {DAY}", f"fetch_day {DAY}"]
    assert calls.count(f"auto_buy {DAY}") == 1
    assert poster.posts == [f"文 {RACE1.rid}"]


def test_レースの無い日は_自動購入の見張りを始めない(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 8, 30)), [], _Poster()
    assert _notifier(tmp_path, clock, [], calls, poster, auto_buy=_AutoBuy(calls)).run(DAY) == 1
    assert calls == ["sync"]


def test_自動購入の見張りを始められなければ_知らせて通知は続ける(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster, auto_buy=_AutoBuy(calls, fail=True)).run(DAY, prepare=False)
    assert poster.posts[0].startswith("⚠ 自動購入の見張りを始められませんでした。今日は自動では買いません")
    assert "uv が見つかりません" in poster.posts[0]
    assert poster.posts[1:] == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]


def test_オッズの記録を付けても_通知の順番と時刻と投稿は変わらない(tmp_path: Path) -> None:
    plain_clock, plain, plain_poster = _Clock(datetime(2025, 4, 19, 9, 0)), [], _Poster()
    _notifier(tmp_path / "なし", plain_clock, [RACE1, RACE2], plain, plain_poster).run(DAY)
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 0)), [], _Poster()
    watch = _OddsWatch(calls)
    assert _notifier(tmp_path / "あり", clock, [RACE1, RACE2], calls, poster, odds_watch=watch).run(DAY) == 0
    assert [call for call in calls if not call.startswith("odds_watch")] == plain
    assert (poster.posts, clock.naps, clock.now) == (plain_poster.posts, plain_clock.naps, plain_clock.now)
    # 朝の準備の前に1回だけ始め、最後の通知のあとに止める。見るのは、通知が読んだレースの一覧
    assert calls.index("odds_watch 始める") == 1 and calls[-1] == "odds_watch 止める"
    assert [race.rid for race in watch.races()] == [RACE1.rid, RACE2.rid]


def test_オッズの記録を始められなくても_知らせを出さずに通知は続ける(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    watch = _OddsWatch(calls, fail=True)
    assert _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster, odds_watch=watch).run(DAY, prepare=False) == 0
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]


def test_レースの無い日は_オッズの記録を始めない(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 8, 30)), [], _Poster()
    assert _notifier(tmp_path, clock, [], calls, poster, odds_watch=_OddsWatch(calls)).run(DAY) == 1
    assert calls == ["sync"]


def test_予想に失敗したら知らせて次のレースへ(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster, run_fail=RACE1.rid).run(DAY, prepare=False)
    assert poster.posts[0].startswith(f"⚠ {RACE1.label} の予想を通知できませんでした。\n予想できません")
    assert poster.posts[1] == f"文 {RACE2.rid}"


def test_結果が作られなかったら知らせる(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    notifier = _notifier(tmp_path, clock, [RACE1], calls, poster, run_silent=RACE1.rid)
    assert notifier.notify(RACE1) is False
    assert "予想の結果が作られませんでした" in poster.posts[0]


def test_朝の準備が失敗しても知らせてレースごとの通知は続ける(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1], calls, poster, fetch_fail="fetch_day").run(DAY)
    assert f"run_day {DAY}" not in calls
    assert poster.posts[0].startswith("⚠ 朝の準備（速報の取り込み）に失敗しました")
    assert poster.posts[1] == f"文 {RACE1.rid}"


def test_元DBが使用中で予想に失敗したら待ってやり直す(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 50)), [], _Poster()
    assert _notifier(tmp_path, clock, [RACE1], calls, poster, run_locked=1).run(DAY, prepare=False) == 0
    assert calls == [f"fetch_race {RACE1.rid}", f"run_race {RACE1.rid}", f"fetch_race {RACE1.rid}", f"run_race {RACE1.rid}"]
    assert clock.naps == [20.0]
    assert poster.posts == [f"文 {RACE1.rid}"]


def test_元DBが使用中のまま発走が近づいたら知らせて次のレースへ(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster, run_locked=2).run(DAY, prepare=False)
    # 9:55:00 と 9:55:20 は 20 秒待ってやり直し、3回目で成功する
    assert calls.count(f"run_race {RACE1.rid}") == 3
    assert clock.naps[:2] == [20.0, 20.0]
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]
    # ずっと使用中なら、発走 4 分前を切ったところ（3回目の失敗）であきらめて知らせる
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    _notifier(tmp_path, clock, [RACE1], calls, poster, run_locked=99).run(DAY, prepare=False)
    assert calls.count(f"run_race {RACE1.rid}") == 3
    assert poster.posts[0].startswith(f"⚠ {RACE1.label} の予想を通知できませんでした。")


def test_レースの一覧を読み直せなくても前に読んだ一覧で続ける(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    # 1回目（起動時）は読め、待つ間の読み直し（2〜4回目）は元DB が使用中
    assert _notifier(tmp_path, clock, [RACE1, RACE2], calls, poster, schedule_locked=(2, 3, 4)).run(DAY, prepare=False) == 0
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]
    assert 20.0 not in clock.naps


def test_起動時に元DBが使用中なら待って読み直す(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    assert _notifier(tmp_path, clock, [RACE1], calls, poster, schedule_locked=(1,)).run(DAY, prepare=False) == 0
    assert clock.naps[0] == 20.0
    assert poster.posts == [f"文 {RACE1.rid}"]


def _win5_notifier(tmp_path: Path, clock: _Clock, calls: list[str], poster: _Poster, win5: _Win5) -> DayNotifier:
    store = ForecastStore(tmp_path)
    return DayNotifier(minutes_before=10, schedule=_Schedule([RACE1, RACE2]), fetcher=_TimedFetcher(calls, clock),
                       runner=_Runner(store, calls), message=_Message(), poster=poster, store=store,
                       now=lambda: clock.now, sleep=clock.sleep, log=lambda _: None, win5=win5, win5_minutes=25)


def _timeline(calls: list[str]) -> list[str]:
    return [call for call in calls if not call.startswith("run_race")]


def test_WIN5は25分前に裏で始め_終わったら投稿し_レースの通知は待たない(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    win5 = _Win5(WIN5_SLOT, calls, clock, done_at=datetime(2025, 4, 19, 10, 16))
    assert _win5_notifier(tmp_path, clock, calls, poster, win5).run(DAY, prepare=False) == 0
    assert _timeline(calls) == [f"fetch_race {RACE1.rid} 09:55", "win5 start 10:10", "win5 post 10:16:00", f"fetch_race {RACE2.rid} 10:20"]
    assert poster.posts == [f"文 {RACE1.rid}", "文 WIN5", f"文 {RACE2.rid}"]


def test_WIN5の予想が長引いてもレースの通知は発走10分前ちょうどに行い_そのあとWIN5を投稿する(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    win5 = _Win5(WIN5_SLOT, calls, clock, done_at=datetime(2025, 4, 19, 10, 24))
    _win5_notifier(tmp_path, clock, calls, poster, win5).run(DAY, prepare=False)
    assert _timeline(calls) == [f"fetch_race {RACE1.rid} 09:55", "win5 start 10:10", f"fetch_race {RACE2.rid} 10:20", "win5 post 10:24:00"]
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}", "文 WIN5"]


def test_1レース目の発走までにWIN5の予想が終わらなければ止めて間に合わなかったと知らせる(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    win5 = _Win5(WIN5_SLOT, calls, clock, done_at=None)
    assert _win5_notifier(tmp_path, clock, calls, poster, win5).run(DAY, prepare=False) == 0
    assert "win5 cancel 10:35" in calls and not any(call.startswith("win5 post") for call in calls)
    assert poster.posts[:2] == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]
    assert poster.posts[2] == f"⚠ {WIN5_SLOT.label} の予想が1レース目の発走に間に合わなかったので、WIN5 は投稿しません。"


def test_WIN5を始められなくても知らせてレースの通知を続ける(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    win5 = _Win5(WIN5_SLOT, calls, clock, fail_start=True)
    _win5_notifier(tmp_path, clock, calls, poster, win5).run(DAY, prepare=False)
    assert poster.posts[1].startswith(f"⚠ {WIN5_SLOT.label} の予想を通知できませんでした。\nWIN5 の取り込みに失敗")
    assert poster.posts[2] == f"文 {RACE2.rid}"


def test_WIN5の無い日と間に合わない日はWIN5だけ飛ばす(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    _win5_notifier(tmp_path, clock, calls, poster, _Win5(None, calls, clock)).run(DAY, prepare=False)
    assert not any(call.startswith("win5") for call in calls)
    assert poster.posts == [f"文 {RACE1.rid}", f"文 {RACE2.rid}"]
    # 1レース目の発走（10:35）の 8 分前を過ぎて起動したら、WIN5 は飛ばす
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 10, 28)), [], _Poster()
    late = ScheduledRace("2025041905010103", "東京", 3, "", datetime(2025, 4, 19, 11, 0))
    store = ForecastStore(tmp_path)
    DayNotifier(minutes_before=10, schedule=_Schedule([late]), fetcher=_Fetcher(calls), runner=_Runner(store, calls), message=_Message(),
                poster=poster, store=store, now=lambda: clock.now, sleep=clock.sleep, log=lambda _: None,
                win5=_Win5(WIN5_SLOT, calls, clock, done_at=datetime(2025, 4, 19, 10, 30)), win5_minutes=25).run(DAY, prepare=False)
    assert not any(call.startswith("win5") for call in calls)
    assert poster.posts == [f"文 {late.rid}"]


def test_WIN5だけ今すぐは終わるまで待って投稿する_締め切りは見ない(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 20, 0)), [], _Poster()
    win5 = _Win5(WIN5_SLOT, calls, clock, done_at=datetime(2025, 4, 19, 20, 4))
    assert _win5_notifier(tmp_path, clock, calls, poster, win5).notify_win5(WIN5_SLOT)
    assert calls == ["win5 start 20:00", "win5 post 20:04:00"]
    assert poster.posts == ["文 WIN5"]


class _Results:
    """その日の成績の代わり。前の日 ``2025-04-18`` がまだ投稿されていないことにする。結果待ちは無い。"""

    def days(self, since: str, before: str) -> list[str]:
        return ["2025-04-18"]

    def waiting(self, day: str) -> int:
        return 0

    def build(self, day: str) -> RaceNotice:
        return RaceNotice(f"成績 {day}")


class _ResultFetcher(_Fetcher):
    def fetch_results(self, day: str) -> None:
        self._record(f"fetch_results {day}")


def _notifier_with_results(tmp_path: Path, clock: _Clock, races: list[ScheduledRace], calls: list[str], poster: _Poster) -> DayNotifier:
    store = ForecastStore(tmp_path / "予想")
    return DayNotifier(minutes_before=10, schedule=_Schedule(races), fetcher=_ResultFetcher(calls), runner=_Runner(store, calls),
                       message=_Message(), poster=poster, store=store, now=lambda: clock.now, sleep=clock.sleep, log=lambda _: None,
                       results=_Results(), posted=PostedResults(tmp_path / "投稿", "中央-"))


def test_朝に前の日の成績を投稿し_最後のレースの30分後にその日の成績を投稿する(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 40)), [], _Poster()
    assert _notifier_with_results(tmp_path, clock, [RACE1, RACE2], calls, poster).run(DAY) == 0
    assert calls[:3] == ["sync", "fetch_results 2025-04-18", f"fetch_day {DAY}"]      # さかのぼりは出馬表の取り込みのあと、朝の準備の前
    assert calls[-1] == f"fetch_results {DAY}"
    assert poster.posts == ["成績 2025-04-18", f"文 {RACE1.rid}", f"文 {RACE2.rid}", f"成績 {DAY}"]
    assert clock.now == datetime(2025, 4, 19, 11, 0)                                  # 最後の発走 10:30 の 30 分後
    assert PostedResults(tmp_path / "投稿", "中央-").has(DAY)


def test_レースの無い日も_前の日の成績は投稿する(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 8, 30)), [], _Poster()
    assert _notifier_with_results(tmp_path, clock, [], calls, poster).run(DAY) == 1
    assert calls == ["sync", "fetch_results 2025-04-18"]
    assert poster.posts == ["成績 2025-04-18"]


def test_成績の段でつまずいても_レースの通知は続ける(tmp_path: Path) -> None:
    clock, calls, poster = _Clock(datetime(2025, 4, 19, 9, 55)), [], _Poster()
    blocked = tmp_path / "投稿"
    blocked.write_text("フォルダを作れないように、同じ名前のファイルを置く", encoding="utf-8")
    store = ForecastStore(tmp_path / "予想")
    notifier = DayNotifier(minutes_before=10, schedule=_Schedule([RACE1]), fetcher=_ResultFetcher(calls), runner=_Runner(store, calls),
                           message=_Message(), poster=poster, store=store, now=lambda: clock.now, sleep=clock.sleep, log=lambda _: None,
                           results=_Results(), posted=PostedResults(blocked, "中央-"))
    assert notifier.run(DAY, prepare=False) == 0
    assert f"文 {RACE1.rid}" in poster.posts
