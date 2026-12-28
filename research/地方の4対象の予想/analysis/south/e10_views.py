"""確率の見方を足す試し: 時系列オッズの動き（売れ方の速さ・急な売れ・人気の変化）を単勝に、枠の近さを枠連・枠単に足す。

- 足す前 = 予想・締め切りの見立て・枠連の市場の3つ。係数は「作る」の半年を入れ替えて決め、「選ぶ」には「作る」の係数を当てる（pricing.walk）。
- 採る決まり: 当たった組の対数尤度（1レースあたり）が、作るで +0.002 以上、選ぶでも上がること。
    python e10_views.py
出力は south/08-足した見方の効き.md。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import common
import compare
import pricing
import terms

BASE = ["lqp", "lqc", "ll"]
#: 足す材料（日本語の名前 → 券種と列）。動きは log(今 ÷ 前) を大きさでそろえずに使う（係数で合う）。
ADD = {
    "直前5分の動き": ("単勝", ["m_move5"]), "直前10分の動き": ("単勝", ["m_move10"]), "直前20分の動き": ("単勝", ["m_move20"]), "直前45分の動き": ("単勝", ["m_move45"]), "最初のオッズからの動き": ("単勝", ["m_move_first"]),
    "動きの速まり（直前10分と、その前の10分の差）": ("単勝", ["speed"]), "急に売れた（直前10分で2割以上下がった）": ("単勝", ["surge"]), "人気の変化（最初の順位との差）": ("単勝", ["rank_move"]),
    "複勝の売れ方と単勝の食い違い": ("単勝", ["m_place_vs_win"]), "動きの材料の全部": ("単勝", ["m_move5", "m_move10", "m_move20", "m_move_first", "speed", "surge", "rank_move", "m_place_vs_win"]),
    "同じ枠どうし": ("枠連", ["same"]), "隣の枠": ("枠連", ["next"]), "同じ枠どうし（枠単）": ("枠単", ["same"]), "隣の枠（枠単）": ("枠単", ["next"]),
}


def with_moves(table: pd.DataFrame, offset: int) -> pd.DataFrame:
    deck = pd.read_parquet(setup.DATA / f"deck-K{offset}.parquet", columns=["race_id", "horse_no", "win", "win_first", "m_move5", "m_move10", "m_move20", "m_move45", "m_move_first", "m_place_vs_win"])
    moves = [name for name in deck if name.startswith("m_")]
    deck[moves] = deck[moves].fillna(0.0)
    deck["speed"], deck["surge"] = 2 * deck["m_move10"] - deck["m_move20"], (deck["m_move10"] < np.log(0.8)).astype(float)
    first = deck["win_first"].fillna(deck["win"])
    deck["rank_move"] = (deck["win"].groupby(deck["race_id"]).rank() - first.groupby(deck["race_id"]).rank()) / 10.0
    out = table.merge(deck.drop(columns=["win", "win_first"]).rename(columns={"horse_no": "a"}), on=["race_id", "a"], how="left")
    extra = [name for name in deck if name.startswith("m_")] + ["speed", "surge", "rank_move"]
    out[extra] = out[extra].fillna(0.0)
    return out.assign(same=(out["a"] == out["b"]).astype(float), next=((out["a"] - out["b"]).abs() == 1).astype(float))


def main() -> None:
    common.lower_priority()
    lines = []
    for offset in (14, 12):
        table = with_moves(pd.read_parquet(terms.path(offset)), offset)
        ground = compare.likelihood(compare.priced(table, {}))
        for title, (kind, names) in ADD.items():
            found = compare.likelihood(pricing.walk(table) if not names else compare.priced(table, {kind: [*BASE, *names]}))
            gain = [(found[(kind, name)] - ground[(kind, name)]) * 1000 for name in setup.PERIODS]
            lines.append([str(offset), kind, title, *[f"{value:+.2f}" for value in gain], "採る" if gain[0] >= 2 and gain[1] > 0 else "採らない"])
            print(lines[-1], flush=True)
    text = common.table(["時刻", "券種", "足した見方", "作る 差×1000", "選ぶ 差×1000", "判断"], lines)
    (setup.OUT / "08-足した見方の効き.md").write_text("# 確率の見方を足した効き（当たった組の対数尤度の差）\n\n" + text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
