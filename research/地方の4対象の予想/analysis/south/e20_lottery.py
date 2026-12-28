"""くじとの比べ: 「どのレースを残すか」で良くなった分が、たまたまでも出るくらいのものかを確かめる。

    python e20_lottery.py            # 出力は south/data/seen/lottery.csv

- 今の形で買ったレースの中から、案が残したのと同じ数だけを、期間ごとにくじで選ぶ（買う組と賭け金は変えない）。3期間のうちいちばん悪い回収率を、くじ 4,000 回と比べる。
- 並べ方や形をたくさん試したうちの1番は、くじでも良く見える。くじの並べ方を試した数（TRIED 通り）だけ作り、その1番と比べた割合も出す。
- 使うのは、もう見た3期間だけ。ここで良くても、将来の成績の約束にはならない。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import common
import e18_rates
import forms
import orders
import outcomes
import rates
import seen

ROUNDS, CHUNK = 4000, 500
TRIED = len(orders.ORDERS) + 2          # 並べ方の数 ＋ レースを残す形（単勝がある・両方が出た）
KEEP = ("単勝で線を超えた馬がいるレースだけ", "単勝と枠連の両方が出たレースだけ")


def worst_by_lot(races: pd.DataFrame, counts: dict[str, int], rounds: int, dice: np.random.Generator) -> np.ndarray:
    """くじで選んだときの、3期間でいちばん悪い回収率（``rounds`` 回）。"""
    worst = np.full(rounds, np.inf)
    for period, count in counts.items():
        some = races[races["period"] == period]
        stake, paid = some["stake"].to_numpy(np.float32), some["paid"].to_numpy(np.float32)
        for first in range(0, rounds, CHUNK):
            size = min(CHUNK, rounds - first)
            picks = np.argpartition(dice.random((size, len(some)), dtype=np.float32), count - 1, axis=1)[:, :count]
            worst[first:first + size] = np.minimum(worst[first:first + size], paid[picks].sum(axis=1) / stake[picks].sum(axis=1))
    return worst


def compare(offset: int, model: str, name: str, dice: np.random.Generator) -> dict:
    table = outcomes.table(offset, model)
    everything, kept = e18_rates.race_table(outcomes.picked(table)), e18_rates.race_table(forms.FORMS[name](table))
    counts = kept.groupby("period").size().to_dict()
    back = kept.groupby("period")[["paid", "stake"]].sum()
    got = float((back["paid"] / back["stake"]).min())
    lots = worst_by_lot(everything, counts, ROUNDS, dice)
    best = lots[:ROUNDS // TRIED * TRIED].reshape(-1, TRIED).max(axis=1)
    return {"分前": offset, "予想": model, "形": name, **{f"{period}のレース": counts[period] for period in seen.NAMES}, "いちばん悪い期間": got, "くじの真ん中": np.median(lots), "くじの上位5%": np.quantile(lots, 0.95),
            "くじがこれ以上になる割合": float((lots >= got).mean()), f"くじ{TRIED}通りの1番の真ん中": np.median(best), f"くじ{TRIED}通りの1番がこれ以上になる割合": float((best >= got).mean())}


def main() -> None:
    common.lower_priority()
    dice, rows = np.random.default_rng(20261228), []
    for offset in (14, 12):
        for model in seen.FORMS:
            rows += [compare(offset, model, name, dice) for name in KEEP]
            print(pd.DataFrame(rows[-len(KEEP):]).round(3).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(seen.FOLDER / "lottery.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    sys.exit(main())
