"""枠連・枠単（と馬連・馬単）の、買う時刻に見えている組の表を作る。

- 組の当たる確率: 予想の勝つ確率（qp）・締め切りの見立ての単勝の市場（qc）・買う時刻の単勝の市場（qm）から、tickets.py で作る。2着以下の割り振りの指数は POWER。
- 枠連は、買う時刻に見えている枠連のオッズ（live）が本当にある。枠単・馬単・馬連には無いので、qc などから見積もる（pair_lab.py）。
- final（確定オッズ）と paid（払戻。1 円あたり）は、学ぶときの答えと精算にだけ使う。

    python pair_table.py 10 [8 12]        # 前の研究の予想（transfer-K<分>-b5）で作る
出力は south/data/pairs-K<分>.parquet。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import base
import bench
import common
import frame
import odds
import tickets

KINDS = ("枠連", "枠単", "馬連", "馬単")
POWER = 0.85          # e05 で使った値（2022〜2023 年の並びに合う大きさ）


def one_race(some: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """1レースの組の表。``columns`` は、出す列の名前 → 勝つ確率の列。馬は買う時刻にオッズのあった全部。"""
    out = None
    for name, source in columns.items():
        part = tickets.probabilities(tickets.order_table(some[source].to_numpy(), POWER, POWER), some["horse_no"].to_numpy(), some["frame_no"].to_numpy(), KINDS)
        out = part.drop(columns=["c", "p"]) if out is None else out
        out[name] = part["p"].to_numpy(dtype="float32")
    return out


def horses(offset: int) -> pd.DataFrame:
    table = bench.load(offset, "")
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame"]).drop_duplicates(["race_id", "horse_no"])
    table = table.merge(entries, on=["race_id", "horse_no"], how="left")
    table["frame_no"] = table["frame_no"].fillna(table["frame"])
    close = table["m_prob"] / np.exp(table["drift_full"].fillna(0).clip(-1.5, 1.5))
    table["m_close"] = close / close.groupby(table["race_id"]).transform("sum")
    return table


def with_answers(table: pd.DataFrame, offset: int, period: str = "作る＋選ぶ") -> pd.DataFrame:
    """枠連の買う時刻のオッズと、確定オッズ・払戻を付ける。"""
    live = odds.live(setup.TARGET, period, offset)[1].rename(columns={"odds": "live"}).assign(ticket="枠連")
    table = table.merge(live, on=["race_id", "ticket", "a", "b"], how="left")
    paid = pd.read_parquet(base.DATA / "payouts.parquet")
    parts = []
    for kind in KINDS:
        part = table[table["ticket"] == kind].merge(odds.final(kind, setup.TARGET, period)[["race_id", "a", "b", "odds"]].rename(columns={"odds": "final"}), on=["race_id", "a", "b"], how="left")
        parts.append(part.merge(paid.loc[paid["ticket"] == kind, ["race_id", "a", "b", "payout"]], on=["race_id", "a", "b"], how="left"))
    out = pd.concat(parts, ignore_index=True)
    out["paid"] = out.pop("payout").fillna(0) / 100.0
    return out


def main() -> None:
    common.lower_priority()
    for offset in [int(v) for v in sys.argv[1:]]:
        table = horses(offset)
        table = table[table["frame_no"].notna()]
        parts = [one_race(some, {"qm": "m_prob", "qc": "m_close", "qp": "p_close"}).assign(race_id=race) for race, some in table.groupby("race_id", sort=False)]
        out = with_answers(pd.concat(parts, ignore_index=True), offset)
        out = out.merge(table.drop_duplicates("race_id")[["race_id", "race_date", "venue"]], on="race_id")
        out.to_parquet(setup.DATA / f"pairs-K{offset}.parquet", index=False)
        print(f"K={offset}: {len(out):,} 組・{out['race_id'].nunique():,} レース・枠連のオッズがある割合 {out.loc[out['ticket'] == '枠連', 'live'].notna().mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
