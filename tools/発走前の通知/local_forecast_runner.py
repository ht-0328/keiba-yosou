"""地方の予想（local_predict.py。予想モデルの predict と荒れ具合の予想）を別プロセスで動かす。"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from 発走前の通知.folders import FACTS_WARM_SCRIPT, LOCAL_LOG_NAME, LOCAL_PREDICT_SCRIPT
from 発走前の通知.forecast_runner import ForecastRunner
from 発走前の通知.local_forecast_store import LocalForecastStore

#: 予測する時点（predict の --timing）。
RACE_DAY = "当日"
DAY_BEFORE = "前日"
#: 当日の時点が「馬体重がまだ DB にありません」で失敗したと見る言葉。
_WEIGHT_MISSING = "馬体重"


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class LocalForecastRunner:
    """地方には朝の全レースの予想（複勝の勝負レースの計画）が無い。``facts_cache``（事実表の写しの置き場所）を渡すと、``run_day`` は
    その日の事実表の写しを作り（``warm_facts.py``。70 秒ほど）、発走前の予想に ``--facts-cache`` で渡す（予想のたびに事実表を全部作らずに済み、
    1レースが 4 分半ほどから 1 分ほどになる）。写しを作れなくても通知は続ける（予想が事実表を全部作り、写しも書く）。渡さなければ ``run_day`` は何もしない。
    発走前は当日の時点で予想し、馬体重がまだ DB に無くて失敗したら前日の時点（オッズだけ）で予想する
    （地方競馬DATA の馬体重は発走の 15 分前まで届かないことがある）。結果は predict の JSON と券種ごとの中荒れ以上の確率
    （通知の文には使わない。通知のときの推奨買目を作り直す研究「地方の期待度」の確かめが読む）と直前の買い目（型・印・買い目。当日の時点だけ。前日の時点では理由つきの「なし」）を ``LocalForecastStore`` の場所に書く。2つは ``local_predict.py`` が同じ接続で出す
    （地方の全成績の事実表を作るのが1回で済む。毎回新しいプロセスなので、レースを重ねても遅くならない）。
    別プロセスの動かし方と記録は中央と同じ ``ForecastRunner``（``program`` に local_predict.py を渡す）。"""

    def __init__(self, *, store: LocalForecastStore | None = None, process: ForecastRunner | None = None,
                 log: Callable[[str], None] = _stderr, facts_cache: Path | None = None, warm: ForecastRunner | None = None) -> None:
        self._store = store or LocalForecastStore()
        self._process = process or ForecastRunner(program=("python", str(LOCAL_PREDICT_SCRIPT)), log_name=LOCAL_LOG_NAME)
        self._log = log
        self._facts_cache = facts_cache
        self._warm = warm or ForecastRunner(program=("python", str(FACTS_WARM_SCRIPT)), log_name=LOCAL_LOG_NAME)

    def run_day(self, day: str, until: datetime | None = None) -> None:
        self._log(f"{day}: 地方は朝の全レースの予想を作らない（レースごとに発走前に予想する）")
        if self._facts_cache is None:
            return
        try:
            self._warm.run(["--local", "--day", day, "--facts-cache", str(self._facts_cache)], f"{day} の事実表の写しの準備", day)
        except RuntimeError as error:
            self._log(f"事実表の写しを作れませんでした。発走前の予想が事実表を全部作ります。{error}")

    def run_race(self, rid: str, day: str) -> None:
        self._store.path(rid).parent.mkdir(parents=True, exist_ok=True)
        try:
            self._predict(rid, day, RACE_DAY)
        except RuntimeError as error:
            if _WEIGHT_MISSING not in str(error):
                raise
            self._log(f"{rid}: 馬体重がまだ DB に無いので、前日の時点（オッズだけ）で予想します")
            self._predict(rid, day, DAY_BEFORE)

    def log_path(self, day: str) -> Path:
        return self._process.log_path(day)

    def _predict(self, rid: str, day: str, timing: str) -> None:
        cache = ["--facts-cache", str(self._facts_cache)] if self._facts_cache is not None else []
        arguments = [*cache, "--upset-out", str(self._store.upset_path(rid)),
                     "--late-out", str(self._store.late_path(rid)), "--late-odds", str(self._store.odds_history_path(rid)),
                     "--kochi-out", str(self._store.kochi_final_path(rid)),
                     "predict", rid, "--timing", timing, "--format", "json", "--out", str(self._store.path(rid))]
        self._process.run(arguments, f"{rid} の予想（{timing}の時点）", day)
