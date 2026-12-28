"""高知ファイナルの判断を、決めた方式と同じ道すじで作る（kochi/evaluate_final.py の、成績を数える前まで）。

材料の表 → 予想（2026-03-31 までのレースで1回学んだもの）→ 代替の予想 → strategy.decide。売れ方の指数は、2027 年からも 2026 年の値を使う。
改善の候補（kochi/candidates_live.py）があれば、同じ入力（decided と同じ引数）から、別の方式の名前で記録する。
"""

from __future__ import annotations

import sys

import places
import arrived_mode
import live_candidates
import record_files

FOLDER = places.HERE.parent / "kochi"
sys.path.insert(0, str(FOLDER))

import backtest  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import evaluate_final as last  # noqa: E402
import final_fit  # noqa: E402
import here  # noqa: E402
import k01_table  # noqa: E402
import pandas as pd  # noqa: E402

LATEST = 2026


def with_later_years(powers: dict[int, dict], end: str) -> dict[int, dict]:
    """売れ方の指数の無い年（2027 年〜）に、決めた方式の最後の年の値を入れる。"""
    return powers | {year: powers[LATEST] for year in range(LATEST + 1, int(end[:4]) + 1)}


def decided(minutes: int, board: backtest.Board) -> tuple[list[decision.Decision], dict[str, str]]:
    """決めた方式の（判断, 作れなかったレース → 理由）。``board`` は、買う時刻に見えている表を全レースぶん持つもの（backtest.board）。"""
    return backtest.decided(board), {}


def decide_arrived(mode: arrived_mode.ArrivedMode, end: str) -> None:
    """届いた分の版。材料の表は当日のオッズを使わないので、決めた方式の段が作ったものを、そのまま使う。"""
    mode.install()
    starts, table = [here.FINAL_FROM], pd.read_parquet(here.table_file(end))
    data = final_fit.Data((mode.model,), "最後", end)
    scores, _ = final_fit.walk(data, last.NAMES, starts=starts)
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD))
    rows = last.seen_horses(table, mode.model, "最後")
    board = backtest.board(mode.model, "最後", rows, scores[mode.model], last.spare_scores(data, rows, starts), with_later_years(last.powers_of(mode.model), end))
    mode.save(places.MAIN_METHOD, *decided(mode.model, board))
    failed |= live_candidates.record(base.KOCHI_FINAL, mode.model, live, (board,), mode.save_as)
    live_candidates.note(mode.name, failed)


def main() -> None:
    end = places.must_be_parallel()
    places.open_copy(here.TARGET)
    common.lower_priority()
    mode = arrived_mode.ArrivedMode.read(sys.argv[1:], base.KOCHI_FINAL)
    if mode:
        return decide_arrived(mode, end)
    record_files.clear(base.KOCHI_FINAL, keep=places.CURRENT_METHOD)
    k01_table.main(end)
    starts, table = [here.FINAL_FROM], pd.read_parquet(here.table_file(end))
    data = final_fit.Data(places.MINUTES, "最後", end)
    scores, _ = final_fit.walk(data, last.NAMES, starts=starts)
    live, failed = live_candidates.load(FOLDER, (places.MAIN_METHOD, places.CURRENT_METHOD))
    for minutes in places.MINUTES:
        rows = last.seen_horses(table, minutes, "最後")
        board = backtest.board(minutes, "最後", rows, scores[minutes], last.spare_scores(data, rows, starts), with_later_years(last.powers_of(minutes), end))
        record_files.save(places.MAIN_METHOD, base.KOCHI_FINAL, minutes, *decided(minutes, board))
        failed |= live_candidates.record(base.KOCHI_FINAL, minutes, live, (board,))
    live_candidates.note(base.KOCHI_FINAL, failed)


if __name__ == "__main__":
    main()
