"""もう見た3期間の、候補の全部（当たる確率 1% 以上の単勝と枠連）に、実際の払戻と、運を除いた当たりの見込みを付けた表。並べ方・線・直しの比べは、この表から買う組を選んで足すだけで数える。

    python outcomes.py 14 12          # 決めた方式の予想と、その半分ずつの予想の3通りを作る

- 払戻と返還は money.py で精算する（1点 100 円）。返還の組は stake が 0。
- ev_all・ev_south は、決めた方式の予想の半分ずつ（全場で学んだ予想・南関東で学んだ予想）で付けた期待値。
- 決めた方式の買い目を、この表から選び直したものが、保存してある買い目と同じことを確かめる。
出力は south/data/seen/outcomes-<予想>-K<分>.parquet。
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import setup

import base
import chosen
import common
import luck_free
import money
import seen

LEAST = 0.01          # 当たる確率がこれより低い組は、どの形でも買わない
KEYS = seen.KEYS


def finals(ids: set[str]) -> pd.DataFrame:
    """確定オッズ（final）と、その市場の割合（q）。評価だけに使う。"""
    parts = []
    for ticket in ("単勝", "枠連"):
        table = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", sorted(ids))])
        table = table[table["odds"] > 0].assign(ticket=ticket)
        inverse = 1.0 / table["odds"]
        parts.append(table.assign(q=inverse / inverse.groupby(table["race_id"]).transform("sum"), final=table["odds"])[[*KEYS, "final", "q"]].astype({"a": int, "b": int}))
    return pd.concat(parts, ignore_index=True)


def candidates_of(offset: int, form: str) -> pd.DataFrame:
    """当たる確率 1% 以上で、売られている券種の候補（決めた方式の予想には、半分ずつの予想の値も付ける）。"""
    table = seen.options(offset, form)[[*KEYS, "p", "ev", "pay", "live_frame", "lw"]]
    for half in seen.FORMS[1:] if form == chosen.FORM else ():
        other = seen.options(offset, half)[[*KEYS, "p", "ev"]].rename(columns={"p": f"p_{half}", "ev": f"ev_{half}"})
        table = table.merge(other, on=KEYS, how="left")
    horses = seen.horses(offset)[["race_id", "horse_no", "frame_no"]].rename(columns={"horse_no": "a", "frame_no": "frame_of"}).assign(ticket="単勝")
    table = table.merge(horses, on=["race_id", "ticket", "a"], how="left")          # 単勝の馬の枠
    sold = seen.given(offset).sold
    on_sale = [ticket in sold.get(race, ()) for race, ticket in zip(table["race_id"], table["ticket"])]
    return table[np.array(on_sale) & (table["p"] >= LEAST).to_numpy()].reset_index(drop=True)


def make(offset: int, form: str, book: money.Book) -> pd.DataFrame:
    table = candidates_of(offset, form)
    held = set(book.payouts["race_id"])
    done = money.settle(table[table["race_id"].isin(held)].assign(c=0, stake=100), book)
    done = done.merge(finals(set(done["race_id"])), on=KEYS, how="left", suffixes=("", "_確定"))
    done = done.merge(seen.races()[["race_id", "date", "venue", "period"]], on="race_id", how="left")
    done = done.assign(back=done["payout"] / 100.0, won=(done["payout"] > 0).astype(float))
    done["mix"], weights = luck_free.mixed(done.assign(q=done["q"].where(~done["refunded"])))
    for (ticket, name), weight in weights.items():
        print(f"K{offset} {form} {ticket}: {name} に使う重み（定数・確定の市場・予想・買う時刻の見込み） {np.round(weight, 2).tolist()}", flush=True)
    return done.drop(columns=["c", "paid", "refunded_stake"])


def path(offset: int, form: str = chosen.FORM):
    return seen.FOLDER / f"outcomes-{form}-K{offset}.parquet"


@lru_cache(maxsize=None)
def table(offset: int, form: str = chosen.FORM) -> pd.DataFrame:
    return pd.read_parquet(path(offset, form))


def picked(some: pd.DataFrame, frame_ev: float = chosen.RULE.frame_ev, frame_points: int = chosen.RULE.frame_points, single_ev: float = chosen.RULE.single_ev, value: str = "ev") -> pd.DataFrame:
    """買う組（strategy.options_for と同じ選び方を、全レースまとめて行う）。``value`` は期待値の列。"""
    order = some.sort_values(["race_id", value, "p"], ascending=[True, False, False], kind="stable")
    frames = order[(order["ticket"] == "枠連") & (order[value] >= frame_ev)]
    single = order[(order["ticket"] == "単勝") & (order[value] >= single_ev)]
    return pd.concat([frames[frames.groupby("race_id").cumcount() < frame_points], single[single.groupby("race_id").cumcount() < 1]], ignore_index=True)


def confirm(offset: int) -> int:
    held = seen.saved_bets(offset)
    finished = set(table(offset)["race_id"])
    left, right = [set(map(tuple, part.loc[part["race_id"].isin(finished), KEYS].astype({"a": int, "b": int}).to_numpy().tolist())) for part in (picked(table(offset)), held)]
    if left != right:
        raise ValueError(f"K{offset}: 選び直した買い目が保存分と違います（{len(left ^ right)} 点）")
    return len(left)


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    for offset in [int(word) for word in sys.argv[1:]]:
        for form in seen.FORMS:
            made = make(offset, form, book)
            made.to_parquet(path(offset, form), index=False)
            print(f"K{offset} {form}: 候補 {len(made):,} 組・{made['race_id'].nunique():,} レース", flush=True)
        print(f"K{offset}: 決めた方式の買い目 {confirm(offset):,} 点は保存分と同じ", flush=True)


if __name__ == "__main__":
    main()
