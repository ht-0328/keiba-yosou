"""単勝の狙い馬の値（締め切りの見立ての期待値）を作る別のプロセス（aimed_value.py）を、判断と並べて動かす。高知ファイナルと交流重賞の本番の部品が使う。

- 判断の始めに ``start`` で始め、判断ができたら ``values`` で値を読み、最後に必ず ``stop`` で止めて、書いたファイルを消す。
- 値は、通知の ◎ と単勝の狙い馬に使うだけで、買い目には使わない。作れなかったとき・間に合わなかったときは空で、理由を記録に残す（通知は、狙い馬なしで出る）。
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import live_places

import close_value  # noqa: E402
import live_odds  # noqa: E402
from live_race import LiveRace  # noqa: E402
from material import Material  # noqa: E402

#: 値を作るプログラムと、それを待つ上限（判断の始めからの秒。通知が判断を待つ上限の 180 秒より短くする）。記録での名前。
SCRIPT, SECONDS, NOTE = live_places.HERE / "aimed_value.py", 120.0, "単勝の狙い馬の値"
Started = tuple[subprocess.Popen, Path]


def buy_minutes() -> int:
    """買う時刻（発走の何分前か）。断面を読む所（live_odds.LiveOdds）が持つ、形の分との差から読む。"""
    return live_places.MODEL_MINUTES - getattr(live_odds.odds._raw, "_shift", live_places.MODEL_MINUTES - live_places.BUY_MINUTES)


def start(race: LiveRace, folder: Path) -> Started | None:
    """別のプロセスを始める。``folder`` は、値のファイルを置く所（その対象の本番の作業フォルダ）。オッズの発表が届いていなければ始めない。"""
    if race.arrival is None:
        return None
    out = folder / f"aimed-{race.race_id}-{time.time_ns()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-W", "ignore", str(SCRIPT), race.race_id, "--target", race.target, "--at", str(race.arrival.at), "--buy", str(buy_minutes()), "--out", str(out)]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), out


def values(started: Started | None, left: float, notes: dict) -> dict[int, float]:
    """別のプロセスが作った値（馬番 → 締め切りの見立ての期待値。決まりを満たさない馬は NaN）。``left`` 秒まで待つ。作れなかったら空で、理由を ``notes`` に残す。"""
    if started is None:
        notes[NOTE] = "作らなかった（オッズの発表が届いていない）"
        return {}
    process, out = started
    try:
        process.wait(timeout=max(1.0, left))
        body = json.loads(out.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        notes[NOTE] = "間に合わなかった"
        return {}
    except (OSError, ValueError) as error:
        notes[NOTE] = f"読めなかった（{type(error).__name__}）"
        return {}
    notes[NOTE] = body.get("失敗") or body.get("記録")
    return {int(horse["horse_no"]): float("nan") if horse[close_value.COLUMN] is None else float(horse[close_value.COLUMN]) for horse in body.get("馬", [])}


def stop(started: Started | None) -> None:
    """別のプロセスを止めて、書いたファイルを消す（終わっていれば、消すだけ）。"""
    if started is None:
        return
    process, out = started
    if process.poll() is None:
        process.kill()
        process.wait()
    for path in out.parent.glob(f"{out.name}*"):
        path.unlink(missing_ok=True)


def attach(material: Material, found: dict[int, float]) -> Material:
    """馬の表に、締め切りの見立ての期待値の列を足す。値が無ければ、そのまま。"""
    if not found:
        return material
    column = material.horses["horse_no"].astype(int).map(found).astype(float)
    return dataclasses.replace(material, horses=material.horses.assign(**{close_value.COLUMN: column}))
