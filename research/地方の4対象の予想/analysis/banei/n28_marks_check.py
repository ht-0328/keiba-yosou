"""印の付け替え（買う馬を ◎ にする）で、買い目が1点も変わらないことを確かめ、印ごとの成績を直す前と後で並べる。 n28_marks_check.py

直す前の印は strategy.marks_of（買い目を決める前の印）。買い目は、保存済みの data/bets-ばんえい-<期間>-K<分>.parquet と見送りの理由に、行の順まで比べる。
読むのは「作る」「選ぶ」だけ。保存済みの表は書き換えない。出力: banei/12-印の付け替え.md
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pandas as pd

import runs
import backtest
import base
import common
import decision
import money
import n24_chosen
import pipeline
import saved
import strategy

NAMES = {"勝率": 1, "連対率": 1, "三着以内率": 1, "単勝の回収率": 1, "複勝の回収率": 1}


def bought(one: decision.Decision) -> set[int]:
    return {number for _, *used, _ in one.bets for number in used if number}


def outside(made: list[decision.Decision]) -> int:
    """◎ がどの買い目にも入らないレースの数。"""
    return sum(next(number for number, mark in one.marks.items() if mark == "◎") not in bought(one) for one in made if one.bets)


def win_not_top(made: list[decision.Decision]) -> tuple[int, int]:
    """（単勝を買う馬が ◎ でないレース, 単勝を買うレース）"""
    wins = [(one, bet[1]) for one in made for bet in one.bets if bet[0] == "単勝"]
    return sum(one.marks.get(number) != "◎" for one, number in wins), len(wins)


def compare(period: str, minutes: int, main: tuple[pd.DataFrame, pd.DataFrame], backup: tuple[pd.DataFrame, pd.DataFrame], book: money.Book) -> tuple[list, list[str]]:
    made, missing = backtest.decisions(period, *main, book, backup=backup)          # ここで全レースが decision.problems を通る（通らなければ止まる）
    whole = pd.concat([main[1], backup[1][~backup[1]["race_id"].isin(set(main[1]["race_id"]))]], ignore_index=True)
    horses = pd.concat([main[0], backup[0][~backup[0]["race_id"].isin(set(main[0]["race_id"]))]], ignore_index=True)
    tail = f"{base.BANEI}-{period}-K{minutes}"
    old = pd.read_parquet(base.DATA / f"bets-{tail}.parquet")
    pd.testing.assert_frame_equal(old, saved.table(made, horses, whole))
    for name, now in (("missing", missing), ("skips", saved.skipped(made))):
        assert json.loads((base.DATA / f"{name}-{tail}.json").read_text(encoding="utf-8")) == now, name
    first = {race: strategy.marks_of(part) for race, part in horses[horses["race_id"].isin({one.race_id for one in made})].groupby("race_id")}
    before = [replace(one, marks=first[one.race_id]) for one in made]
    assert all(set(one.marks) == set(two.marks) for one, two in zip(before, made))
    assert all(one.marks == two.marks for one, two in zip(before, made) if not two.bets)
    moved = Counter(old_one.marks[number] for old_one, one in zip(before, made) if one.bets for number, mark in one.marks.items() if mark == "◎")
    row = [f"{period}・{minutes} 分前", len(old), sum(bool(one.bets) for one in made), f"{outside(before)} → {outside(made)}", f"{win_not_top(before)[0]} → {win_not_top(made)[0]}（{win_not_top(made)[1]} レース中）", "・".join(f"{mark} {moved[mark]}" for mark in decision.MARKS if moved[mark])]
    lines = []
    for label, keep in (("買ったレースだけ", True), ("全レース（見送りも入る）", False)):
        tables = [backtest.mark_table(period, [one for one in some if one.bets or not keep], horses, book) for some in (before, made)]
        rows = [[mark, *[f"{tables[0][name].get(mark, float('nan')):,.0f} → {tables[1][name].get(mark, float('nan')):,.0f}" for name in ("頭数",)],
                 *[f"{common.pct(tables[0][name].get(mark, float('nan')))} → {common.pct(tables[1][name].get(mark, float('nan')))}" for name in NAMES],
                 *[f"{tables[0][name].get(mark, float('nan')):.1f} → {tables[1][name].get(mark, float('nan')):.1f}" for name in ("平均人気", "平均オッズ")]] for mark in tables[0].index]
        lines += [f"### {period}・{minutes} 分前・{label}", "", common.table(["印", "頭数", *NAMES, "平均人気", "平均オッズ"], rows), ""]
    print(row, flush=True)
    return row, lines


def main() -> None:
    common.lower_priority()
    book, backup, rows, lines = money.Book.read(), pipeline.blind_backup("作る＋選ぶ", n24_chosen.SEEDS), [], []
    for minutes in (14, 12):
        main_tables = n24_chosen.tables(minutes)
        for period in ("作る", "選ぶ"):
            row, some = compare(period, minutes, main_tables, backup, book)
            rows.append(row)
            lines += some
    head = ["期間", "買い目（保存済みと同じ）", "買ったレース", "◎ が買い目に入らないレース", "単勝を買う馬が ◎ でないレース", "◎ になった馬の、直す前の印"]
    text = ["# 印の付け替え（買う馬を ◎ にする）の前と後", "", "2026-12-28 の最後の評価のあとに、印の付け方だけを直した。買い目は変わらない（保存済みの表と、行の順まで同じ）。", "", common.table(head, rows), "", "## 印ごとの成績（直す前 → 後）", "", *lines]
    (runs.FOLDER / "12-印の付け替え.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
