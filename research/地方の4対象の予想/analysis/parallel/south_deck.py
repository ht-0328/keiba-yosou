"""南関東の「買う時刻の表」（deck）を、並行記録のために作る。south/decks.py の make の代わりに使う（表を作る部品は、決めた方式と同じ a05・a08 をそのまま呼ぶ）。

- 記録の初日より前のレースは、研究で保存した表（最後の評価で使ったもの）の行を、そのまま使う。全部を作り直すと、表にほかの日の行が増えたときに、
  同じオッズの馬の人気順と、レースの中の足し算の最後の桁が変わり、月ごとに学び直すモデルを通して、買い目が1割ほど変わってしまう
  （a05 の並べ替えが、同じ時刻の行の順を保たないため。表の行が増えるたびに、過去の日の買い目まで動く）。
- 記録の初日からのレースは、1レースずつ作って足す。ほかの日・ほかのレースの行に左右されないので、何度作り直しても同じ表になる。
- ``arrived`` を渡すと、そのレースだけ、断面を「届いていた発表」のものにする（届いた分の版）。届いていた発表より新しい発表は、動きの材料にも使わない。
  古さ（age）は、発走の何分前の発表かをそのまま入れる。ただし、買う時刻より 20 分を超えて古いときは、決めた方式の部品（age − 形の分 で見る）が
  「古い」と見るように、「形の分 − 買う時刻の分」を足す。``unknown`` のレースは、表に入れない。
"""

from __future__ import annotations

import contextlib
import io
import sys
from collections.abc import Collection, Mapping
from pathlib import Path

import pandas as pd

import places

FOLDER = places.HERE.parent / "south"
if str(FOLDER) not in sys.path:
    sys.path.insert(0, str(FOLDER))

import setup  # noqa: E402
import a05_snapshots  # noqa: E402
import a08_deck  # noqa: E402
import ahead  # noqa: E402
import base  # noqa: E402
import decks  # noqa: E402

RESEARCH = places.ORIGINAL / "south" / "data"
MIDDLE = "1"
Arrived = Mapping[str, tuple[int, int]]          # race_id → （届いていた発表の時刻, 買う時刻の分）


def research_rows(offset: int, folder: Path = RESEARCH) -> pd.DataFrame:
    """研究で保存した表の、記録の初日より前のレースの行（読むだけ）。"""
    deck = pd.read_parquet(folder / f"deck-K{offset}-最後.parquet")
    return deck[deck["race_date"] < places.START].reset_index(drop=True)


def one_race(rows: pd.DataFrame, facts: pd.DataFrame, post: pd.DataFrame, offset: int, arrival: tuple[int, int] | None = None) -> pd.DataFrame | None:
    """1レースの買う時刻の表。``rows`` はそのレースの断片、``facts`` はその特徴量、``post`` はその発走時刻（k・post）。表にできなければ None。"""
    if rows.empty or facts.empty or post.empty:
        return None
    moved = post
    if arrival:
        rows, moved = rows[(rows["kubun"] != MIDDLE) | (rows["t"] <= arrival[0])], post.assign(post=arrival[0] + offset)
    with contextlib.redirect_stdout(io.StringIO()):
        snap = a05_snapshots.build(rows, moved, (offset,))[offset]
    if snap.empty:
        return None
    if arrival:
        snap["age"] = float(post["post"].iloc[0]) - snap["t_dec"]
        old = snap["age"] - arrival[1] > base.STALE_MINUTES
        snap.loc[old, "age"] += offset - arrival[1]
    deck = a08_deck.build(snap, facts)
    return deck if len(deck) else None


def joined(old: pd.DataFrame, parts: list[pd.DataFrame]) -> pd.DataFrame:
    """研究の行のあとに、新しいレースの行を足した表。列の並びと型は、研究の表に合わせる。"""
    if not parts:
        return old
    new = pd.concat(parts, ignore_index=True)
    if set(new.columns) != set(old.columns):
        raise ValueError(f"研究で保存した表と、列が違う: {sorted(set(new.columns) ^ set(old.columns))}")
    new = new[list(old.columns)]
    for name in old.columns:
        if new[name].dtype != old[name].dtype:
            with contextlib.suppress(TypeError, ValueError):
                new[name] = new[name].astype(old[name].dtype)
    return pd.concat([old, new], ignore_index=True)


def fresh_parts(offset: int, end: str, arrived: Arrived, unknown: Collection[str]) -> list[pd.DataFrame]:
    """記録の初日からのレースの表（開催日・レースの順）。"""
    races = decks.south_races(places.START, end)
    races = races[~races["race_id"].isin(set(unknown))].sort_values(["date", "race_id"])
    if races.empty:
        return []
    table, facts, post = decks.snapshots(set(races["key"])), decks.features(places.START, end, set(races["race_id"])), a05_snapshots.post_times()
    rows_of, facts_of = dict(tuple(table.groupby("key"))), dict(tuple(facts.groupby("race_id")))
    parts = []
    for race in races.itertuples():
        if race.key not in rows_of or race.race_id not in facts_of:
            continue
        part = one_race(rows_of[race.key], facts_of[race.race_id], post[post["k"] == int(race.key)], offset, arrived.get(race.race_id))
        parts += [part] if part is not None else []
    return parts


def make(wanted: tuple[int, ...], last: str = "", arrived: Arrived | None = None, unknown: Collection[str] = ()) -> None:
    """``wanted`` の時刻の表を作って、決めた方式の部品が読む場所（south/data/deck-K<分>-最後.parquet）に書く。"""
    if last != ahead.LAST:
        raise ValueError("並行記録が作るのは、最後の期間の表だけです")
    end = ahead.span(last)[1]
    for offset in wanted:
        old = research_rows(offset)
        deck = joined(old, fresh_parts(offset, end, arrived or {}, unknown))
        deck.to_parquet(setup.DATA / f"deck-K{offset}{ahead.ending(last)}.parquet", index=False)
        print(f"K={offset}: 研究の表 {old['race_id'].nunique():,} レース・足した {deck['race_id'].nunique() - old['race_id'].nunique():,} レース（届いた分 {len(arrived or {})}）", flush=True)
