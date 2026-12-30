"""買う時刻に見えていた馬ごとの表を作る。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s02_table.py" 南関東 14 < /dev/null

- 入るのは、買う時刻に単勝オッズが出ていた馬の全部（あとで取り消した馬も入る。着順の無い馬を先に落とさない）。
- 買う時刻より後の情報（確定オッズ・着順・払戻・返還）は、答えの列（final_win・finish・win_pay・place_pay・refund）にだけ入れる。
- 能力の予想（a_*）は、前の研究が「その年より前の年だけ」で学んだもの（オッズを使わない）。
- 断面が 20 分より古いレース（base.STALE_MINUTES）は入れない。
出力は 単勝の探索/<対象>/table-K<分>.parquet。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import places

import base  # noqa: E402
import common  # noqa: E402
import market_rows  # noqa: E402

KEYS = ["race_id", "horse_no"]
ABILITIES = ("lgb_win", "lgb_rank", "lgb_top2", "lgb_top3")
#: 前の時刻の単勝の割合（列の名前 → 断面の名前）。買う時刻の 3 分前の分は earlier で足す。
EARLIER = {"m_20": "K20", "m_30": "K30", "m_60": "K60"}
RACE_COLUMNS = ["race_id", "date", "venue", "race_no", "distance", "starters", "track", "going_dirt", "post_time", "grade", "age_code"]


def snaps(folder: Path, spec: str, which: str) -> pd.DataFrame:
    return pd.read_parquet(folder / f"snap-{spec}.parquet", filters=[("which", "==", which)]).drop_duplicates("race_id").sort_values("race_id").reset_index(drop=True)


def earlier(folder: Path, minutes: int, ids: set[str]) -> dict[str, pd.DataFrame]:
    """前の時刻の単複枠の断面（列の名前 → race_id・raw）。"""
    found = {}
    for name, which in ({"m_3": f"K{minutes + 3}"} | EARLIER).items():
        raw = snaps(folder, "0B41", which)
        found[name] = raw[raw["race_id"].isin(ids)].reset_index(drop=True)
    return found


def market(folder: Path, minutes: int, entries: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    """買う時刻のオッズの列（market_rows.table）。保存した断面から作る。"""
    now = snaps(folder, "0B41", f"K{minutes}")
    return market_rows.table(now[now["race_id"].isin(ids)].reset_index(drop=True), snaps(folder, "0B42", f"K{minutes}"), earlier(folder, minutes, ids), entries, minutes)


def own_results(entries: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """4対象のレースの、馬と結果の列（4対象の研究の entries・payouts・refunds から）。"""
    table = entries[[*KEYS, "frame", "sex", "age", "finish", "final_win"]]
    paid = pd.read_parquet(base.DATA / "payouts.parquet", filters=[("race_id", "in", ids), ("ticket", "in", ["単勝", "複勝"])])
    for ticket, name in (("単勝", "win_pay"), ("複勝", "place_pay")):
        part = paid[(paid["ticket"] == ticket) & (paid["a"] > 0)].groupby(["race_id", "a"], as_index=False)["payout"].sum().rename(columns={"a": "horse_no", "payout": name})
        table = table.merge(part.astype({"horse_no": int}), on=KEYS, how="left")
    refunds = pd.read_parquet(base.DATA / "refunds.parquet")
    refunds = refunds[refunds["kind"] == "馬"].assign(refund=True).rename(columns={"number": "horse_no"})[[*KEYS, "refund"]].drop_duplicates()
    return table.merge(refunds.astype({"horse_no": int}), on=KEYS, how="left")


def other_results(first: str) -> pd.DataFrame:
    """対象外のレースの、馬と結果の列（4対象の研究の entries・payouts には行が無いので、前の研究の特徴量の表から）。走らなかった馬は返還。性別は無い。"""
    columns = [*KEYS, "frame_no", "ran", "finish", "win_odds", "win_payout", "place_payout", "f_age"]
    facts = pd.read_parquet(common.FEATURES, columns=columns, filters=[("year", ">=", int(first[:4]))]).astype({"horse_no": int})
    facts = facts.rename(columns={"frame_no": "frame", "win_odds": "final_win", "win_payout": "win_pay", "place_payout": "place_pay", "f_age": "age"})
    return facts.assign(refund=~facts["ran"].astype(bool), sex=np.nan).drop(columns="ran")


def build(target: str, minutes: int) -> pd.DataFrame:
    folder = places.folder(target)
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] == target) & (races["date"] >= places.FIRST[target])]
    ids = list(races["race_id"])
    entries = pd.read_parquet(base.DATA / "entries.parquet", filters=[("race_id", "in", ids)]).astype({"horse_no": int, "frame": int})
    table = market(folder, minutes, entries, set(ids))
    results = other_results(places.FIRST[target]) if target == base.OTHER else own_results(entries, ids)
    table = table.merge(results, on=KEYS, how="left")          # 結果の表に無い馬（対象外で、特徴量の表に行の無い馬）は、返還として数えない
    table[["win_pay", "place_pay"]] = table[["win_pay", "place_pay"]].fillna(0.0).astype(float)
    table["refund"] = table["refund"].fillna(target == base.OTHER).astype(bool)
    for name in ABILITIES:
        ability = pd.read_parquet(common.DATA / f"ability-{name}.parquet", filters=[("race_id", "in", sorted(set(table["race_id"])))]).rename(columns={"score": f"a_{name}"})
        table = table.merge(ability.astype({"horse_no": int}), on=KEYS, how="left")
    return table.merge(races[RACE_COLUMNS], on="race_id", how="left")


def check(table: pd.DataFrame) -> pd.DataFrame:
    """年ごとの確かめ（レースの数・買う時刻の1番人気の単勝の回収率・馬連と能力の予想のあるレース・返還の馬・着順が無くて返還でもない馬）。"""
    year = table["date"].str[:4]
    first = table[table["win"] == table.groupby("race_id")["win"].transform("min")].drop_duplicates("race_id")
    first = first[~first["refund"]]
    return pd.DataFrame({"レース": table.groupby(year)["race_id"].nunique(), "1番人気の単勝": first.groupby(first["date"].str[:4])["win_pay"].mean() / 100.0,
                         "馬連あり": table[table["q_quinella"].notna()].groupby(year)["race_id"].nunique(), "能力あり": table[table["a_lgb_win"].notna()].groupby(year)["race_id"].nunique(),
                         "返還の馬": table.groupby(year)["refund"].sum(), "着順なしで返還でない": table[(table["finish"].fillna(0) == 0) & ~table["refund"]].groupby(year).size()})


def main() -> None:
    target, minutes = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else places.MINUTES
    table = build(target, minutes)
    table.to_parquet(places.folder(target) / f"table-K{minutes}.parquet", index=False)
    print(f"{len(table):,} 頭・{table['race_id'].nunique():,} レース", flush=True)
    print(check(table).round(3).to_string())


if __name__ == "__main__":
    main()
