"""2022〜2023 年の「買う時刻の表」を、NV-Link の元ファイル（0B41）から作る。今までの表（a05・a08）と同じ列・同じ作り方。

    uv run python "research/地方の予想の作り直し/analysis/a52_early_decks.py" check          # 2025 年の一部で、今の表と同じ値になるかを確かめる
    uv run python "research/地方の予想の作り直し/analysis/a52_early_decks.py" 2022 2023      # その年の表を作る

- 1〜2 分おきの断面を全部は表にせず、買う時刻に要るもの（発走 K 分前・その 5・10・20・45 分前・最初・確定）だけを選んでから、a05 と同じ部品に渡す。
- 答え（着順・払戻）の付け方と材料は a08 のまま。元DB も NV-Link も使わない。
出力は data/early-deck-K<K>.parquet（K は 10 と 12）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a05_snapshots as snapshots  # noqa: E402
import a08_deck  # noqa: E402
import common  # noqa: E402
import raw_odds  # noqa: E402

OFFSETS = (10, 12)
BATCH = 500
CHECK_RACES = 400
WINDOW = 60          # 今の表のもとの断片は、最後の途中の断面から 60 分前までと、いちばん最初の断面だけを残していた（列の意味をそろえるため、同じに切る）


def races_of(years: list[int]) -> pd.DataFrame:
    """発走時刻の分かるレース（race_key・k・post）。"""
    ids = pd.read_parquet(common.FEATURES, columns=["race_id"], filters=[("year", "in", years)])["race_id"].drop_duplicates()
    posts = snapshots.post_times()
    keys = pd.DataFrame({"race_key": (ids.str[:10] + ids.str[14:16]).to_numpy()})
    keys["k"] = keys["race_key"].astype("int64")
    return keys.merge(posts, on="k", how="inner").sort_values("race_key").reset_index(drop=True)


def has_odds(record: bytes) -> bool:
    """単勝のオッズが1頭でも出ている断面か（発売の始めは空のことがある）。"""
    return bool(np.isfinite(raw_odds.parse_o1(pd.Series([record]))["win"]).any())


def needed(found: list[bytes], post: int) -> tuple[list[tuple[str, int, bytes]], dict[int, int]]:
    """その馬券を買う時刻に要る断面（データ区分・発表時刻・中身）だけと、買う時刻ごとの、それまでに発表された断面の数。"""
    middles, finals = {}, []
    for record in found:
        at = raw_odds.minute(record)
        if at is None:
            continue
        kind = chr(record[2])
        if kind == raw_odds.MIDDLE:
            middles[at] = record          # 同じ分なら、あとに届いたほう
        else:
            finals.append((kind, at, record))
    every = sorted(middles)
    times = np.array([at for at in every if at >= post - WINDOW])          # 発走から数える（最後の発表から数えると、買う時刻より後の発表で範囲が変わる）
    if len(every) and every[0] < times[0] and has_odds(middles[every[0]]):
        times = np.concatenate([every[:1], times])
    wanted = {int(times[0])} if len(times) else set()
    for offset in OFFSETS:
        seen = times[times <= post - offset]
        if not len(seen):
            continue
        wanted.add(int(seen[-1]))
        for back in snapshots.BACK:
            before = seen[seen <= seen[-1] - back]
            if len(before):
                wanted.add(int(before[-1]))
    keep = [("1", at, middles[at]) for at in sorted(wanted)]
    return keep + finals[:1] + finals[1:][-1:], {offset: int((times <= post - offset).sum()) for offset in OFFSETS}          # 断面の数は、買う時刻までの分だけ


def rows(races: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """断面の行（a05 の NAMES の列）と、レースごと・買う時刻ごとの断面の数。"""
    heads, raws, counts = [], [], {}
    for race in races.itertuples():
        path = raw_odds.CACHE / race.race_key[:4] / f"0B41{race.race_key}.rtd"
        if not path.exists():
            continue
        keep, count = needed(raw_odds.records(path), int(race.post))
        counts[race.k] = count
        for kind, _, record in keep:
            heads.append((race.race_key, kind, record[27:35].decode("ascii")))
            raws.append(record)
    if not raws:
        return pd.DataFrame(columns=snapshots.NAMES), pd.DataFrame(columns=list(OFFSETS), dtype=int)
    parsed = raw_odds.parse_o1(pd.Series(raws))
    row, column = np.nonzero(np.isfinite(parsed["win"]))
    head = pd.DataFrame(heads, columns=["key", "kubun", "announced"]).iloc[row].reset_index(drop=True)
    table = head.assign(win_total=parsed["totals"][row, 0], horse_no=column + 1, win=parsed["win"][row, column], plo=parsed["place_low"][row, column], phi=parsed["place_high"][row, column])
    return table[snapshots.NAMES], pd.DataFrame.from_dict(counts, orient="index")


def snaps_for(races: pd.DataFrame) -> dict[int, pd.DataFrame]:
    parts, started = {offset: [] for offset in OFFSETS}, time.perf_counter()
    posts = races[["k", "post"]]
    for start in range(0, len(races), BATCH):
        table, counts = rows(races.iloc[start:start + BATCH])
        if table.empty:
            continue
        for offset, part in snapshots.build(snapshots.with_times(table), posts, OFFSETS).items():
            parts[offset].append(part.assign(snaps=part["k"].map(counts[offset])))
        if start // BATCH % 10 == 0:
            print(f"{start + BATCH:,}/{len(races):,} レース（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return {offset: pd.concat(some, ignore_index=True) for offset, some in parts.items()}


def make(years: list[int]) -> None:
    names = pd.read_parquet(common.FEATURES, filters=[("year", "==", years[0]), ("race_id", "<", f"{years[0]}0105")]).columns
    features = pd.read_parquet(common.FEATURES, columns=a08_deck.BASE + [name for name in a08_deck.CONTEXT if name in names], filters=[("year", "in", years)])
    for family in a08_deck.abilities():
        features = features.merge(pd.read_parquet(common.DATA / f"ability-{family}.parquet").rename(columns={"score": f"a_{family}"}), on=["race_id", "horse_no"], how="left")
    for offset, snap in snaps_for(races_of(years)).items():
        deck = a08_deck.build(snap, features)
        deck.to_parquet(common.DATA / f"early-deck-K{offset}.parquet", index=False)
        print(f"K={offset}: {len(deck):,} 頭・{deck['race_id'].nunique():,} レース・能力の予想がある馬 {deck['a_lgb_win'].notna().mean():.3f}・断面の古さの中央 {deck['age'].median():.0f} 分", flush=True)


def check() -> None:
    """今の表（元DB の時系列から作ったもの）と、同じレースで値を比べる。"""
    races = races_of([2025]).sample(CHECK_RACES, random_state=1).sort_values("race_key")
    for offset, new in snaps_for(races).items():
        old = pd.read_parquet(common.DATA / f"snap-K{offset}.parquet")
        both = old[old["race_key"].isin(set(new["race_key"]))].merge(new, on=["race_key", "horse_no"], how="outer", suffixes=("", "_new"), indicator=True)
        print(f"K={offset}: 両方にある馬 {(both['_merge'] == 'both').mean():.4f}（{len(both):,} 頭）")
        same = both[both["_merge"] == "both"]
        for name in ("win", "plo", "phi", "total", "age", "win_b5", "win_b10", "win_b20", "win_b45", "win_first", "final_win", "snaps"):
            a, b = same[name].astype(float), same[f"{name}_new"].astype(float)
            print(f"  {name}: 同じ {(np.isclose(a, b) | (a.isna() & b.isna())).mean():.4f}・どちらかだけ空 {(a.isna() != b.isna()).mean():.4f}")


if __name__ == "__main__":
    common.lower_priority()
    if sys.argv[1] == "check":
        check()
    else:
        make([int(year) for year in sys.argv[1:]])
