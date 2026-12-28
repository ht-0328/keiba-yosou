"""市場と動きの材料（m_*）が、買う時刻までの発表だけで作られているかを、本物の断面で1列ずつ確かめる。

買う時刻より後の途中の発表を全部捨てた断面と、捨てない断面の両方から表を作り、材料を1列ずつ比べる。見るのは 2024 年〜2026-03-31 だけ。
    python e17_seen_only.py 14 12          # 出力は south/16-買う時刻までの材料.md
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import a05_snapshots
import a08_deck
import base
import common
import decks


def market(table: pd.DataFrame, post: pd.DataFrame, offset: int) -> pd.DataFrame:
    snap = a05_snapshots.build(table, post, (offset,))[offset].sort_values(["race_key", "horse_no"]).reset_index(drop=True)
    return a08_deck.market_columns(snap)


def gaps(left: pd.DataFrame, right: pd.DataFrame, names: list[str], slack: float = 0.0) -> dict[str, int]:
    """列ごとの、値の違う行の数。"""
    return {name: int((~np.isclose(left[name].astype(float), right[name].astype(float), rtol=0, atol=slack, equal_nan=True)).sum()) for name in names}


def main() -> None:
    common.lower_priority()
    table = decks.snapshots(set(decks.south_races(decks.FIRST, base.FINAL_FROM)["key"]))
    post, rows, counts = a05_snapshots.post_times(), {}, []
    starts = table["k"].map(post.set_index("k")["post"])
    offsets = [int(value) for value in sys.argv[1:]]
    for offset in offsets:
        late = (table["kubun"] == "1") & (table["t"] > starts - offset)
        whole, seen = market(table, post, offset), market(table[~late], post, offset)
        saved = pd.read_parquet(setup.DATA / f"deck-K{offset}.parquet")
        kept = whole.merge(saved[["race_key", "horse_no"]], on=["race_key", "horse_no"]).sort_values(["race_key", "horse_no"]).reset_index(drop=True)
        saved = saved.sort_values(["race_key", "horse_no"]).reset_index(drop=True)
        names = [name for name in whole if name.startswith("m_")]
        same_rows = whole[["race_key", "horse_no"]].equals(seen[["race_key", "horse_no"]]) and kept[["race_key", "horse_no"]].equals(saved[["race_key", "horse_no"]])
        cut, stored = gaps(whole, seen, names), gaps(kept, saved, [name for name in names if name not in ("m_rank", "m_rank_share")], 1e-9)          # 足し算の順による丸めの差だけを許す
        counts.append(f"- {offset} 分前: 捨てた発表の行 {late.sum():,}・比べた馬 {len(whole):,}・行の並び {'同じ' if same_rows else '違う'}・保存した表と値の違う列 {[name for name, count in stored.items() if count] or 'なし'}")
        for name in names:
            rows.setdefault(name, []).append(str(cut[name]))
        print(counts[-1], {name: count for name, count in cut.items() if count}, flush=True)
    text = ["# 市場と動きの材料は、買う時刻までの発表だけで作られているか", "", "数字は、買う時刻より後の発表を捨てたときと捨てないときで、値の違う馬の数（0 なら後の発表を使っていない）。人気順は、同じオッズの馬の並びだけ保存した表と違うことがあるので、保存した表との比べから外した。", "",
            *counts, "", common.table(["材料", *[f"{offset}分前" for offset in offsets]], [[name, *cells] for name, cells in rows.items()]), ""]
    (setup.OUT / "16-買う時刻までの材料.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
