"""高知ファイナルの3連単の払戻率と、どんな組が売れ残っているか（確定オッズ。作る期間と選ぶ期間を別々に）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k03_pool.py"

確定オッズで数えた「市場のくせ」の下調べで、買う時刻の成績ではない。出力は kochi/03-3連単の売れ方.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

RANK_CUT = {1: "1番人気", 2: "2〜3番人気", 4: "4〜6番人気", 7: "7〜9番人気", 10: "10番人気〜"}


def group(rank: pd.Series) -> pd.Series:
    return pd.cut(rank, [0, 1, 3, 6, 9, 99], labels=list(RANK_CUT.values())).astype(str)


def combos(ticket: str) -> pd.DataFrame:
    """ファイナルの全部の組（race_id・a・b・c・odds・paid・3頭の人気の組・期間）。"""
    con = duckdb.connect()
    con.execute("set threads = 4")
    data = base.DATA.as_posix()
    sql = f"""
    with r as (select race_id, date from '{data}/races.parquet' where target = '{here.TARGET}' and date >= '{here.MAKE_FROM}' and date < '{here.FINAL_FROM}'),
    o as (select f.* from '{data}/final-{ticket}.parquet' f join r using (race_id)),
    w as (select race_id, horse_no, row_number() over (partition by race_id order by final_win, horse_no) as rank from '{data}/entries.parquet' join r using (race_id) where final_win > 0),
    p as (select race_id, a, b, c, payout from '{data}/payouts.parquet' where ticket = '{ticket}')
    select o.*, r.date, coalesce(p.payout, 0) / 100.0 as paid, x.rank as ra, y.rank as rb, z.rank as rc
    from o join r using (race_id) left join p using (race_id, a, b, c)
    join w x on x.race_id = o.race_id and x.horse_no = o.a left join w y on y.race_id = o.race_id and y.horse_no = o.b left join w z on z.race_id = o.race_id and z.horse_no = o.c"""
    d = con.execute(sql).df()
    d["period"] = (d["date"] >= here.CHOOSE_FROM).map({False: "作る", True: "選ぶ"})
    return d


def lines(d: pd.DataFrame, key: pd.Series, title: str) -> list[str]:
    """1点 100 円で全部買ったときと、払戻が同じになるように配って買ったとき（1÷オッズの金額）の回収率。"""
    d = d.assign(key=key, weight=1.0 / d["odds"])
    d["back"] = d["weight"] * d["paid"]
    found = d.groupby(["key", "period"]).agg(組=("paid", "size"), 的中=("paid", lambda v: int((v > 0).sum())), 平ら=("paid", "mean"), 金額=("weight", "sum"), 戻り=("back", "sum")).reset_index()
    found["配る"] = found["戻り"] / found["金額"]
    rows = [[row.key, row.period, f"{row.組:,}", row.的中, common.pct(row.平ら), common.pct(row.配る)] for row in found.itertuples()]
    return [f"### {title}", "", common.table(["区分", "期間", "組の数", "的中", "1点100円の回収率", "払戻が同じになる配り方の回収率"], rows), ""]


def main() -> None:
    common.lower_priority()
    out = ["# 高知ファイナルの3連単の払戻率と売れ方（確定オッズの下調べ）", ""]
    d = combos("3連単")
    rate = (1.0 / d["odds"]).groupby([d["date"].str[:4], d["race_id"]]).sum().rdiv(1.0)
    yearly = rate.groupby(level=0).agg(["size", "min", "median", "max"])
    out += ["## 払戻率（オッズから）", "", common.table(["年", "レース", "最小", "中央", "最大"], [[year, int(row["size"]), *[common.pct(row[name], 2) for name in ("min", "median", "max")]] for year, row in yearly.iterrows()]), ""]
    for ticket in ("3連単", "馬単"):
        d = combos(ticket) if ticket != "3連単" else d
        out += [f"## {ticket}", ""] + lines(d, group(d["ra"]), "1着の馬の人気") + lines(d, group(d["rb"]), "2着の馬の人気")
        if ticket == "3連単":
            out += lines(d, group(d["rc"]), "3着の馬の人気")
        out += lines(d, pd.cut(d["odds"], [0, 30, 60, 100, 200, 400, 800, 2000, 1e9]).astype(str), "オッズの帯")
    d = combos("単勝")
    out += ["## 単勝", ""] + lines(d, d["ra"].astype(int).map("{:02d}番人気".format), "人気")
    (here.OUT / "03-3連単の売れ方.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
