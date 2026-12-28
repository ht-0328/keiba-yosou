"""南関東の小さな確かめ: 期待値の帯ごとの実際・買う時刻のあとの取消・単勝の係数を決める期間を替えたとき・同じ日の前のレースとの発走の間隔。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s09_small_checks.py" 14
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import a05_snapshots  # noqa: E402
import board  # noqa: E402
import candidates  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import pandas as pd  # noqa: E402
import pricing  # noqa: E402
import setup  # noqa: E402

EDGES = {"単勝": [1.1, 1.2, 1.35, 1.6, 99], "枠連": [1.2, 1.3, 1.45, 1.7, 2.2, 99]}


def rate(bets: pd.DataFrame, book: money.Book) -> str:
    done = money.settle(bets, book)
    return f"{done['paid'].sum() / done['stake'].sum():.1%}（{int((done['stake'] > 0).sum()):,} 点）"


def bands(kept: pd.DataFrame) -> None:
    for ticket, edges in EDGES.items():
        for name, part in kept[kept["ticket"] == ticket].groupby(pd.cut(kept.loc[kept["ticket"] == ticket, "ev"], edges, right=False), observed=True):
            won = part[part["hit"]]
            print(f"{ticket} 期待値 {name}: {len(part):,} 点・見込み {part['ev'].mean():.2f} → 実際 {part['back'].mean():.1%}（作る {part.loc[part['期間'] == '作る', 'back'].mean():.1%}・選ぶ {part.loc[part['期間'] == '選ぶ', 'back'].mean():.1%}）・当たり {len(won)}／見込み {part['p'].sum():.0f}・当たりの払戻÷見込み {won['back'].sum() / won['pay'].sum():.2f}")


def scratched(kept: pd.DataFrame, horses: pd.DataFrame) -> None:
    """断面にいて、材料の表にいない馬（あとで取消）のいるレース。"""
    races = set(horses.loc[~horses["known"], "race_id"])
    print(f"断面のあとで取り消した馬のいるレース {len(races)} / {horses['race_id'].nunique():,}・そのレースの買い目 {kept['race_id'].isin(races).sum()} 点・そのレースを除いた回収率 {kept.loc[~kept['race_id'].isin(races), 'back'].mean():.1%}（全部 {kept['back'].mean():.1%}）")


def other_plans(offset: int, horses: pd.DataFrame, book: money.Book) -> None:
    """単勝の値付けの係数を、どの期間で決めるかだけを替える。"""
    rows = candidates.single_rows(horses, candidates.bracket_strength(horses, offset, "作る＋選ぶ"))
    date, spans = rows["race_date"], {"24年後半": ("2024-07-01", "2025-01-01"), "25年前半": ("2025-01-01", "2025-07-01"), "作る": setup.PERIODS["作る"], "選ぶ": setup.PERIODS["選ぶ"]}
    for name, (first, end) in spans.items():
        plan = pricing.learn(rows[(date >= first) & (date < end)], "単勝")
        priced = pricing.apply(rows, "単勝", plan)
        bets = replay.bets(horses, priced[["race_id", "ticket", "a", "b", "p", "ev"]])
        some = {part: bets[bets["race_id"].str[:8].between(low.replace("-", ""), high.replace("-", ""), inclusive="left")] for part, (low, high) in setup.HALVES.items()}
        print(f"単勝の係数を {name} で決める: 確率 {plan.view.round(2)}・オッズ {plan.price.round(2)}｜" + "・".join(f"{part} {rate(each, book)}" for part, each in some.items()), flush=True)


def intervals(horses: pd.DataFrame) -> None:
    """同じ日・同じ競馬場の1つ前のレースとの、発走の間隔（当日の傾向の材料が、買う時刻に間に合うか）。"""
    keys = horses.drop_duplicates("race_id")["race_id"]
    start = (keys.str[:10] + keys.str[14:16]).astype("int64").rename("k").to_frame().merge(a05_snapshots.post_times(), on="k").sort_values("k")
    near = start["k"].diff() == 1          # レース番号が1つ違い（同じ日・同じ競馬場）
    gap = start["post"].diff()[near]
    print(f"1つ前のレースとの発走の間隔: 最小 {gap.min():.0f} 分・1%点 {gap.quantile(0.01):.0f} 分・中央 {gap.median():.0f} 分・25 分未満 {(gap < 25).sum()} レース")


def main() -> None:
    common.lower_priority()
    offset, book = int(sys.argv[1]), money.Book.read()
    kept = pd.read_parquet(replay.OUT / "南関東-買った組.parquet")
    kept = kept[kept["offset"] == offset]
    horses = board.build(offset, form=chosen.FORM)
    bands(kept)
    scratched(kept, horses)
    intervals(horses)
    print(f"返還になった買い目 {money.settle(replay.saved(offset), book)['refunded'].sum()} 点")
    other_plans(offset, horses, book)


if __name__ == "__main__":
    main()
