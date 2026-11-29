"""LocalForecastRunner（地方の予想 local_predict.py を動かす）のテスト。予想は動かさず、呼ばれた引数を覚える偽のプロセスを使う。"""

from __future__ import annotations

from pathlib import Path

import pytest

from 発走前の通知.local_forecast_runner import LocalForecastRunner
from 発走前の通知.local_forecast_store import LocalForecastStore

RID = "2026110547150401"
WEIGHT_MISSING = "エラー: 馬体重がまだ DB にありません。馬体重の発表のあとに realtime で速報を取り込んでください。"


class _Process:
    def __init__(self, fail_first: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self._fail_first = fail_first

    def run(self, arguments: list[str], label: str, day: str) -> None:
        self.calls.append(list(arguments))
        if self._fail_first and len(self.calls) == 1:
            raise RuntimeError(f"{label}に失敗しました:\n{self._fail_first}")

    def log_path(self, day: str) -> Path:
        return Path(f"logs/地方-{day}.log")


def _timing(call: list[str]) -> str:
    return call[call.index("--timing") + 1]


def test_当日の時点で予想し_予想と荒れ具合と直前の買い目は開催日のフォルダに書く(tmp_path: Path) -> None:
    process = _Process()
    runner = LocalForecastRunner(store=LocalForecastStore(tmp_path), process=process, log=lambda _: None)
    runner.run_race(RID, "2026-11-05")
    folder = tmp_path / "2026-11-05"
    assert process.calls == [["--upset-out", str(folder / f"{RID}.荒れ具合.json"),
                              "--late-out", str(folder / f"{RID}.直前.json"), "--late-odds", str(folder / "時系列オッズ.duckdb"),
                              "--kochi-out", str(folder / f"{RID}.高知ファイナル.json"),
                              "predict", RID, "--timing", "当日", "--format", "json", "--out", str(folder / f"{RID}.json")]]
    assert (tmp_path / "2026-11-05").is_dir()
    assert runner.log_path("2026-11-05") == Path("logs/地方-2026-11-05.log")


def test_馬体重がまだ無ければ前日の時点で予想し直す(tmp_path: Path) -> None:
    process = _Process(fail_first=WEIGHT_MISSING)
    logs: list[str] = []
    LocalForecastRunner(store=LocalForecastStore(tmp_path), process=process, log=logs.append).run_race(RID, "2026-11-05")
    assert [_timing(call) for call in process.calls] == ["当日", "前日"]
    assert any("前日の時点" in line for line in logs)


def test_馬体重以外の失敗はそのまま伝える(tmp_path: Path) -> None:
    process = _Process(fail_first="ValueError: モデルがありません")
    with pytest.raises(RuntimeError, match="モデルがありません"):
        LocalForecastRunner(store=LocalForecastStore(tmp_path), process=process, log=lambda _: None).run_race(RID, "2026-11-05")
    assert len(process.calls) == 1


def test_朝の全レースの予想は何もしない(tmp_path: Path) -> None:
    process = _Process()
    logs: list[str] = []
    LocalForecastRunner(store=LocalForecastStore(tmp_path), process=process, log=logs.append).run_day("2026-11-05")
    assert process.calls == []
    assert logs and "地方" in logs[0]


def test_写しの置き場所を渡すと_朝に写しを作り_予想にも渡す(tmp_path: Path) -> None:
    process, warm = _Process(), _Process()
    cache = tmp_path / "写し"
    runner = LocalForecastRunner(store=LocalForecastStore(tmp_path), process=process, log=lambda _: None, facts_cache=cache, warm=warm)
    runner.run_day("2026-11-05")
    runner.run_race(RID, "2026-11-05")
    assert warm.calls == [["--local", "--day", "2026-11-05", "--facts-cache", str(cache)]]
    assert process.calls[0][:2] == ["--facts-cache", str(cache)] and "predict" in process.calls[0]


def test_写しを作れなくても朝の準備は止めない(tmp_path: Path) -> None:
    warm = _Process(fail_first="BlockingIOError: DB を別の画面で使用中です")
    logs: list[str] = []
    LocalForecastRunner(store=LocalForecastStore(tmp_path), process=_Process(), log=logs.append, facts_cache=tmp_path, warm=warm).run_day("2026-11-05")
    assert len(warm.calls) == 1 and any("写しを作れませんでした" in line for line in logs)
