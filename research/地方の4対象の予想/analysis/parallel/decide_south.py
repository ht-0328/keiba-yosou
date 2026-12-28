"""南関東の判断を、決めた方式と同じ道すじで作る（south/evaluate_final.py の、成績を数える前まで）。

買う時刻の表（south_deck.py。記録の初日より前は研究で保存した表の行、あとは1レースずつ作る）→ オッズの動き → 先生のずれ → 値付け → strategy.decide。先生は 2026 年用（2025 年までで学んだもの）を、2027 年からも使う（決めた方式は、先生を学び直さない）。
改善の候補（south/candidates_live.py）があれば、同じ入力（decided と同じ引数）から、別の方式の名前で記録する。
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import places
import arrived_mode
import live_candidates
import record_files
import south_deck

FOLDER = places.HERE.parent / "south"
sys.path.insert(0, str(FOLDER))

import setup  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import decks  # noqa: E402
import evaluate  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import strategy  # noqa: E402
import teach  # noqa: E402

LATEST = 2026
NO_ODDS = "発走前のオッズの記録が無い"


def keep_teacher(end: str, folder: Path = teach.MODELS) -> None:
    """2027 年からのレースのために、2026 年用の先生を、その年の名前で置く。"""
    for year in range(LATEST + 1, int(end[:4]) + 1):
        for path in folder.glob(f"*-{LATEST}-s*.txt"):
            goal = path.with_name(path.name.replace(f"-{LATEST}-", f"-{year}-"))
            if not goal.exists():
                shutil.copy2(path, goal)


def rule_at(minutes: int, scores: pd.Series) -> strategy.Rule:
    """推奨度の区切りを入れた決まり（evaluate.texts と同じ）。区切りは「作る」で決めて保存したもの。"""
    lines = evaluate.rate_lines(minutes, scores)
    return replace(chosen.RULE, grades={"A": lines["10%"], "B": lines["30%"], "C": lines["50%"]})


def decided(minutes: int, given: backtest.Inputs, races: pd.DataFrame) -> tuple[list[decision.Decision], dict[str, str]]:
    """決めた方式の（判断, 作れなかったレース → 理由）。``given`` は買う時刻に見えている表（レースごと）、``races`` はその期間の南関東の全レース。"""
    made, missing = backtest.decisions(given, races, rule_at(minutes, evaluate.scores_of(given, chosen.RULE)))
    return made, dict.fromkeys(missing, NO_ODDS)


def written_files(minutes: int) -> list[Path]:
    """決めた方式の段が書いた、買う時刻の表・オッズの動き・先生のずれ（届いた分の版が上書きするので、終わったら戻す）。"""
    return [setup.DATA / f"{name}-K{minutes}-最後.parquet" for name in ("deck", "moves", "raw")]


def decide_arrived(mode: arrived_mode.ArrivedMode) -> None:
    """届いた分の版。買う時刻の表のうち、これから判断するレースの行だけを、届いていた発表の断面で作る。オッズの動きのモデルは、決めた方式と同じものになる。"""
    mode.install()
    decks.make = partial(south_deck.make, arrived=mode.south_arrivals(), unknown=set(mode.unknown()))
    saved = {path: path.read_bytes() for path in written_files(mode.model) if path.exists()}
    try:
        races = pipeline.races_of("最後")
        live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD))
        given, _ = pipeline.given(mode.model, "最後")
        mode.save(places.MAIN_METHOD, *decided(mode.model, given, races))
        failed |= live_candidates.record(base.SOUTH, mode.model, live, (given, races), mode.save_as)
        live_candidates.note(mode.name, failed)
    finally:
        for path, body in saved.items():
            path.write_bytes(body)


def main() -> None:
    end = places.must_be_parallel()
    places.open_copy(base.SOUTH)
    common.lower_priority()
    decks.make = south_deck.make
    mode = arrived_mode.ArrivedMode.read(sys.argv[1:], base.SOUTH)
    if mode:
        return decide_arrived(mode)
    record_files.clear(base.SOUTH, keep=places.CURRENT_METHOD)
    keep_teacher(end)
    races = pipeline.races_of("最後")
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD))
    for minutes in places.MINUTES:
        given, _ = pipeline.given(minutes, "最後")
        record_files.save(places.MAIN_METHOD, base.SOUTH, minutes, *decided(minutes, given, races))
        failed |= live_candidates.record(base.SOUTH, minutes, live, (given, races))
    live_candidates.note(base.SOUTH, failed)


if __name__ == "__main__":
    main()
