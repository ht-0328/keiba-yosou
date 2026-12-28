"""ばんえいの最後の評価の前に、表の欠けと古さを件数だけで確かめる（着順・払戻・オッズの値は読まない。門は開けない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m05_ready.py"
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

base = replay.base
SPANS = {"選ぶ": base.PERIODS[base.BANEI]["選ぶ"], "最後": base.PERIODS[base.BANEI]["最後"]}
TABLES = ("races", "entries", "payouts", "refunds", "sold", "raw-0B41-最後", "final-3連複", "final-0B41-until", "retake-0B41-done")


def races_of(period: str) -> pd.DataFrame:
    first, end = SPANS[period]
    table = pd.read_parquet(base.DATA / "races.parquet")
    return table[(table["target"] == base.BANEI) & (table["date"] >= first) & (table["date"] < end)]


def having(name: str, ids: set[str]) -> int:
    return len(ids & set(pd.read_parquet(base.DATA / f"{name}.parquet", columns=["race_id"])["race_id"]))


def shots(period: str, ids: set[str]) -> None:
    """断面の有る無しと、発表の古さ（分）だけ。オッズの中身の列は読まない。"""
    path = base.DATA / f"raw-0B41{'-最後' if period == '最後' else ''}.parquet"
    table = pd.read_parquet(path, columns=["race_id", "which", "minutes_before"])
    table = table[table["race_id"].isin(ids)]
    for minutes in (14, 12, 30):
        some = table[table["which"] == f"K{minutes}"]
        age = some["minutes_before"] - minutes
        print(f"  {period} K{minutes}: ある {len(some)}・無い {len(ids - set(some['race_id']))}・古い {(age > base.STALE_MINUTES).sum()}・古さの中央 {age.median():.0f} 分・90% 点 {age.quantile(.9):.0f} 分")


def columns_missing() -> None:
    """写しの出走の表の、列ごとの欠けの割合（最後の期間が、選ぶの期間より 1 ポイント以上多い列だけ）。値そのものは出さない。"""
    from ばんえいの予想.banei_runs_repository import BaneiRunsRepository

    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads=4; SET memory_limit='4GB'")
    table = BaneiRunsRepository(con).confirmed()
    con.close()
    share, count = {}, {}
    for period, (first, end) in SPANS.items():
        part = table[(table["ymd"] >= first.replace("-", "")) & (table["ymd"] < end.replace("-", ""))]
        share[period], count[period] = part.isna().mean(), (part["rid"].nunique(), len(part), part["ymd"].max())
    print("確定した出走（レース・頭・最後の日）", count, "列", len(table.columns))
    more = (share["最後"] - share["選ぶ"]).loc[lambda gap: gap > 0.01]
    print("最後の期間で欠けが増えた列:", more.round(3).to_dict() or "なし")


def main() -> None:
    for name in TABLES:
        path = next(base.DATA.glob(f"{name}.*"))
        print(f"{name}: {datetime.fromtimestamp(path.stat().st_mtime):%m-%d %H:%M}")
    print(f"NV の写し: {datetime.fromtimestamp(base.NV_COPY.stat().st_mtime):%m-%d %H:%M}")
    for period in SPANS:
        table = races_of(period)
        ids = set(table["race_id"])
        print(f"{period}: レース {len(ids)}・開催日 {table['date'].nunique()}（{table['date'].min()}〜{table['date'].max()}）・" + "・".join(f"{name} {having(name, ids)}" for name in ("payouts", "sold", "entries", "final-単勝", "final-馬連", "final-3連複")))
        shots(period, ids)
    fresh = races_of("最後").loc[lambda t: t["date"] >= base.UNSEEN_FROM[base.BANEI]]
    print(f"だれも見ていない日 {base.UNSEEN_FROM[base.BANEI]}〜: レース {len(fresh)}・開催日 {fresh['date'].nunique()}")
    cut = pd.read_csv(base.DATA / "final-0B41-until.csv", dtype={"race_id": str, "key": str})
    cut = cut[cut["target"] == base.BANEI]
    print("元ファイルの終わり（発走の何分前まで入っているか）:", len(cut), "レース・ファイル無し", int((~cut["file"].astype(bool)).sum()), "・14 分前より前に切れている", int((cut["left"] > 14).sum()), "・12 分前より前", int((cut["left"] > 12).sum()))
    late = cut[cut["left"] > 12]
    print("  月ごと", late.groupby(late["date"].str[:7]).size().to_dict())
    columns_missing()


if __name__ == "__main__":
    main()
