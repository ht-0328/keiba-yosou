"""2段目を、月ごとに学び直しながら作り、当たり具合を比べる。 n06_stage2.py <分前> [種の番号をカンマ区切り]

出力: data/stage2-K<分前>.parquet（オッズを使う形）・data/stage2-blind.parquet（使わない形）と、画面に対数尤度の表。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import ability
import base
import common
import n04_ability
import stage2


KEEP = ["race_id", "horse_no", "date", "waku", "win", "place_low", "place_high", "m", "s1", "s2", "s3", "p", "place", "abnormal", "won", "a1", "crowd", "now", "log_share", "water", *stage2.NEAR_COLUMNS]


def scores(seeds: list[int], period: str = "作る＋選ぶ") -> pd.DataFrame:
    """種ごとの予想の平均（1段目）。"""
    names = [""] if period != "最後" else ["", "-最後"]
    tables = [pd.concat([pd.read_parquet(runs.DATA / f"ability-{seed}{name}.parquet") for name in names]) for seed in seeds]
    return pd.concat(tables).groupby(["race_id", "horse_no"], as_index=False)[list(stage2.SCORES)].mean()


def deck(minutes: int, seeds: list[int], period: str = "作る＋選ぶ") -> pd.DataFrame:
    """買う時刻に売っていた全部の馬の表（答え合わせの列 place・abnormal・final_share・win_flag も付ける）。"""
    parts = [(name, runs.visible(name, minutes), runs.visible(name, 30)) for name in (["作る＋選ぶ", "最後"] if period == "最後" else ["作る＋選ぶ"])]
    live = pd.concat([part[1] for part in parts])
    before = pd.concat([part[2] for part in parts])[["race_id", "horse_no", "win"]].rename(columns={"win": "win_before"})
    table = live.merge(before, on=["race_id", "horse_no"], how="left").merge(scores(seeds, period), on=["race_id", "horse_no"], how="left")
    features, _ = n04_ability.load(period)
    facts = features[["race_id", "horse_no", "date", "place", "abnormal", "win", "log_share", "waku", "heads", "water"]].rename(columns={"win": "won"})
    table = table.merge(facts, on=["race_id", "horse_no"], how="left")
    whole = table.groupby("race_id")["a1"].transform(lambda values: values.notna().all())
    lost = table.loc[~whole, "race_id"].nunique()
    if lost:
        print("独自予想のそろわないレース", lost)
    table = stage2.prepare(table[whole].reset_index(drop=True))
    table["final_share"] = stage2.centred(table.assign(final=table["log_share"].fillna(table.groupby("race_id")["log_share"].transform("min"))), "final")
    return table


def walk(table: pd.DataFrame, blind: bool = False, first: str = "2024-01") -> pd.DataFrame:
    parts = []
    if blind:          # オッズを使わない形は、世間の割合も材料からの見立てだけにする（m は使う側で crowd から作る）
        table = table.assign(now=0.0, place_gap=0.0, move=0.0)
    month = table["date"].dt.strftime("%Y-%m")
    for name in sorted(month.unique()):
        if name >= first:
            parts.append(stage2.Stage2(blind).fit(table[month < name]).apply(table[month == name]))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    """引数: 分前・種（カンマ区切り）・出力の名前の後ろに付ける字（省ける）。"""
    common.lower_priority()
    minutes = int(sys.argv[1])
    seeds = [int(name) for name in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1]
    tail = sys.argv[3] if len(sys.argv) > 3 else ""
    table = deck(minutes, seeds)
    seen, blind = walk(table), walk(table, blind=True)
    seen[KEEP].to_parquet(runs.DATA / f"stage2-K{minutes}{tail}.parquet", index=False)
    blind[KEEP].to_parquet(runs.DATA / f"stage2-blind{tail}.parquet", index=False)
    last = stage2.Stage2().fit(table)
    print("最後の月の重み 締め切りの見込み", dict(zip(stage2.DRIFT, last.drift.round(2))), "1着", dict(zip(stage2.FIRST, last.weights[1].round(2))), "2着", dict(zip(stage2.SECOND, last.weights[2].round(2))), "3着", last.weights[3].round(2))
    starts = lambda t: ability.starts_of(t["race_id"].to_numpy())
    for period in ("作る", "選ぶ"):
        low, high = base.PERIODS[base.BANEI][period]
        mask = (seen["date"] >= low) & (seen["date"] < high)
        part, dark = seen[mask], blind[(blind["date"] >= low) & (blind["date"] < high)]
        part = part.assign(won=part["won"].fillna(0))
        good = part.groupby("race_id")["won"].transform("sum") == 1
        part, dark = part[good], dark[good.to_numpy()]
        ll = lambda p: round(float(np.log(np.clip(p[(part["won"] == 1).to_numpy()], 1e-6, None)).mean()), 4)
        print(period, len(starts(part)), "レース 対数尤度: 買う時刻の市場", ll(ability.softmax(part["now"].to_numpy(), starts(part))), "締め切りの見込み", ll(part["m"].to_numpy()), "確定の市場", ll(ability.softmax(part["log_share"].fillna(-6).to_numpy(), starts(part))),
              "独自(能力)", ll(ability.softmax(part["a1"].to_numpy(), starts(part))), "世間の見立て", ll(ability.softmax(part["crowd"].to_numpy(), starts(part))), "オッズなしの2段目", ll(dark["p"].to_numpy()), "2段目", ll(part["p"].to_numpy()), flush=True)


if __name__ == "__main__":
    main()
