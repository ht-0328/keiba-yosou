"""南関東の「買う時刻の表」を、いろいろな時刻（発走 K 分前）で作る。作り方は前の研究の a05・a08 と同じ部品（時刻だけを変える）。

    python decks.py 14         # この時刻だけ（省くと全部の時刻）
    python decks.py            # 作る・選ぶの期間と、学ぶための 2024 年前半
    python decks.py --final    # 最後の評価の期間（門を開けたあとに evaluate_final.py が使う）
出力は south/data/deck-K<分>[-最後].parquet。オッズの断面は、前の研究が集めた断片（途中のオッズの全部の発表）から取る。
"""

from __future__ import annotations

import sys

import pandas as pd
import setup

import a05_snapshots
import a08_deck
import ahead
import base
import common

OFFSETS = (1, 2, 3, 5, 8, 10, 12, 14, 15, 18, 20, 30)
FIRST = "2024-01-01"


def south_races(first: str, end: str) -> pd.DataFrame:
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] == setup.TARGET) & (races["date"] >= first) & (races["date"] < end)].copy()
    races["key"] = races["race_id"].str[:10] + races["race_id"].str[14:16]
    return races


def snapshots(keys: set[str]) -> pd.DataFrame:
    """断片のうち、``keys`` のレースの行だけ（読みながら絞る）。"""
    parts = []
    for order, folder in enumerate(a05_snapshots.DEFAULT_FOLDERS):
        for path in sorted(folder.glob("snaps-*")):
            if path.suffix == ".parquet":
                part = pd.read_parquet(path)
            elif path.suffix == ".csv":
                part = pd.read_csv(path, header=None, names=a05_snapshots.NAMES, dtype={"key": str, "kubun": str, "announced": str})
            else:
                continue
            part = part.loc[part["key"].astype(str).isin(keys), a05_snapshots.NAMES]
            parts.append(part.assign(source=order))
    return a05_snapshots.with_times(pd.concat(parts, ignore_index=True))


def features(first: str, end: str, ids: set[str]) -> pd.DataFrame:
    names = pd.read_parquet(common.FEATURES, filters=[("year", "==", 2019)]).columns
    columns = a08_deck.BASE + [name for name in a08_deck.CONTEXT if name in names]
    table = pd.read_parquet(common.FEATURES, columns=columns, filters=[("year", ">=", int(first[:4])), ("race_date", "<", end)])
    table = table[table["race_id"].isin(ids)]
    for family in a08_deck.abilities():
        table = table.merge(pd.read_parquet(common.DATA / f"ability-{family}.parquet").rename(columns={"score": f"a_{family}"}), on=["race_id", "horse_no"], how="left")
    return table


def make(wanted: tuple[int, ...], last: str = "") -> None:
    """``wanted`` の時刻の表を作って保存する。``last`` は ahead の期間の名前（最後の評価の期間は、門が開いていなければ止まる）。"""
    first, end = ahead.span(last) if last else (FIRST, base.FINAL_FROM)
    races = south_races(first, end)
    table = snapshots(set(races["key"]))
    print(f"断面の行 {len(table):,}・レース {table['k'].nunique():,} / {len(races):,}", flush=True)
    facts = features(first, end, set(races["race_id"]))
    for offset, snap in a05_snapshots.build(table, a05_snapshots.post_times(), wanted).items():
        deck = a08_deck.build(snap, facts)
        deck.to_parquet(setup.DATA / f"deck-K{offset}{ahead.ending(last)}.parquet", index=False)
        print(f"K={offset}: {len(deck):,} 頭・{deck['race_id'].nunique():,} レース・断面の古さ 中央 {deck['age'].median():.0f} 分", flush=True)


def main() -> None:
    common.lower_priority()
    make(tuple(int(arg) for arg in sys.argv[1:] if arg.isdigit()) or OFFSETS, ahead.LAST if "--final" in sys.argv else "")


if __name__ == "__main__":
    main()
