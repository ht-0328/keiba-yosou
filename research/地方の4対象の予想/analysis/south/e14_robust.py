"""選んだ形が、少しの違いで崩れないかの確かめ: 乱数の種・先生の形・線の動き・競馬場を1つ抜く・半年ごと・券種の片方だけ。

    python e14_robust.py          # 出力は south/13-頑健さ.md
線や形はここでは選び直さない。
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import replace

import pandas as pd
import setup

import backtest
import board
import chosen
import common
import evaluate
import frame_value
import money
import pipeline
import pricing
import report
import terms

HEAD = ["形", *[f"{offset}分前 {name}" for offset in (chosen.MAIN, chosen.LATE) for name in setup.PERIODS]]


def cell(result: report.Result) -> str:
    v = result.values
    return f"{v['回収率'] * 100:.0f}%（除5 {v['払戻の上位5件を除いた回収率'] * 100:.0f}・購入率{v['購入率']:.0%}）" if v["購入レース"] else "－"


def seeded(offset: int, seed: int) -> backtest.Inputs:
    """種を1つだけ使った予想での、判断に渡す表。"""
    horses = board.build(offset, form=chosen.FORM, seeds=(seed,))
    priced = pricing.walk(terms.build(horses, offset))
    frames = frame_value.table(horses, offset, "作る＋選ぶ", pipeline.weights(offset, horses))
    races = pd.concat([pipeline.races_of(name) for name in setup.PERIODS])
    return backtest.inputs(horses, pipeline.joined(priced, frames), races, board.build(offset, form=chosen.FORM, stale=True))


def main() -> None:
    common.lower_priority()
    book, races = money.Book.read(), {name: pipeline.races_of(name) for name in setup.PERIODS}
    whole, rows = pd.concat(races.values(), ignore_index=True), {}

    def add(title: str, given: backtest.Inputs, rule, keep=None) -> None:
        part = whole if keep is None else whole[keep(whole)]
        bets = backtest.bets_only(given, part, rule)
        for name in setup.PERIODS:
            inside = races[name][races[name]["race_id"].isin(set(part["race_id"]))]
            rows.setdefault(title, []).append(cell(report.evaluate(title, inside, bets[bets["race_id"].isin(set(inside["race_id"]))], book)))
        print(title, rows[title], flush=True)

    for offset in (chosen.MAIN, chosen.LATE):
        given = pipeline.given(offset, "作る＋選ぶ")[0]
        add("選んだ形", given, chosen.RULE)
        for frame, single in itertools.product((1.1, 1.2, 1.3), (1.0, 1.1, 1.2)):
            if (frame, single) != (1.2, 1.1):
                add(f"線を動かす: 枠連 {frame:.1f}・単勝 {single:.1f}", given, replace(chosen.RULE, frame_ev=frame, single_ev=single))
        for points in (1, 2, 3, 8):
            add(f"枠連の点数の上限 {points}", given, replace(chosen.RULE, frame_points=points))
        add("枠連だけ", given, replace(chosen.RULE, single_ev=99.0))
        add("単勝だけ", given, replace(chosen.RULE, frame_ev=99.0))
        for code, venue in ((code, report.VENUE[code]) for code in sorted(whole["venue"].unique())):
            add(f"{venue}を抜く", given, chosen.RULE, lambda table, code=code: table["venue"] != code)
        for form in ("all", "south", "heavy", "alone"):
            add(f"先生の形を替える: {form}", pipeline.given(offset, "作る＋選ぶ", form)[0], chosen.RULE)
        for seed in board.SEEDS:
            add(f"種 {seed} だけ", seeded(offset, seed), chosen.RULE)
    half_rows = []
    for offset in (chosen.MAIN, chosen.LATE):
        bets = backtest.bets_only(pipeline.given(offset, "作る＋選ぶ")[0], whole, chosen.RULE)
        for name, (first, end) in setup.HALVES.items():
            part = whole[(whole["date"] >= first) & (whole["date"] < end)]
            half_rows.append(evaluate.summary_row(f"{offset}分前・{name}", report.evaluate(name, part, bets[bets["race_id"].isin(set(part["race_id"]))], book)))
    text = ["# 選んだ形の頑健さ", "", "線・点数・先生の形・種を1か所だけ替えた。選び直しには使っていない。", "", common.table(HEAD, [[title, *cells] for title, cells in rows.items()]), "", "## 半年ごと", "", common.table(evaluate.HEAD, half_rows), ""]
    (setup.OUT / "13-頑健さ.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
