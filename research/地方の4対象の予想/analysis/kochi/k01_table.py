"""高知の全レースの、馬の材料の表を作る（1行 = 1頭）。学習と、ファイナルの予想の両方に使う。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k01_table.py"

材料の出どころ:
- 今の本番の道具（tools/高知ファイナルの買い目）の材料。同じ部品をそのまま呼ぶ（列の名前は道具と同じ）
- 前の研究の、地方の全競馬場の戦歴から作った材料（f_*）と能力の予想（a_*。年ごとに、その年より前だけで学んだもの）、新しい材料（n_*）
- この研究で足した、着順より評価できるかの材料（g_*。past_runs.py）
買う時刻のあとに除外になった馬も、ファイナルでは表に入れる（買う時刻には走る馬に見えているので）。
単勝オッズの列は確定のもの。買う時刻の値への差し替えは market.py がする。最後の評価の期間の行は入れない。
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
import past_runs  # noqa: E402

from 高知ファイナルの買い目.final_columns import FEATURES, RAW_COLUMNS  # noqa: E402
from 高知ファイナルの買い目.final_features import FinalFeatures  # noqa: E402

ABILITIES = ("lgb_win", "lgb_top3", "lgb_rank")
KEEP = ("race_id", "race_date", "race_no", "horse_id", "horse_no", "frame_no", "finish", "win", "top3", "win_odds", "final", "year", "ran", "jockey_code")


def kochi_runs(end: str) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("set threads = 4")
    return con.execute(f"select {', '.join(RAW_COLUMNS)}, abnormal from '{common.FACTS.as_posix()}' where venue_code = '{here.KOCHI}' and race_date < '{end}' order by race_id, horse_no").df()


def with_late_scratches(runs: pd.DataFrame, finals: set[str]) -> pd.DataFrame:
    """ファイナルの、競走除外（買う時刻には出走馬だった）の馬を「出走した」とみなした表。"""
    out = runs.copy()
    late = out["race_id"].isin(finals) & out["abnormal"].isin(["2", "3"])
    out.loc[late, "ran"] = True
    return out


def tool_materials(runs: pd.DataFrame, finals: set[str]) -> pd.DataFrame:
    """今の道具の材料。人気ごとの3着以内率は 2019 年までの走で数える（あとの成績を見ない）。"""
    features = FinalFeatures()
    rates = features.popularity_rates(runs[runs["race_date"].astype(str) < "2020-01-01"])
    ordinary = features.build(runs, rates)
    scratched = set(runs.loc[runs["race_id"].isin(finals) & runs["abnormal"].isin(["2", "3"]), "race_id"])
    seen = features.build(with_late_scratches(runs, finals), rates)
    table = pd.concat([ordinary[~ordinary["race_id"].isin(scratched)], seen[seen["race_id"].isin(scratched)]], ignore_index=True)
    ran = runs.set_index(["race_id", "horse_no"])["ran"]
    table["ran"] = ran.reindex(pd.MultiIndex.from_frame(table[["race_id", "horse_no"]].astype({"horse_no": int}))).to_numpy()
    return table[list(dict.fromkeys([*KEEP, *FEATURES]))]


def main(end: str = here.FINAL_FROM) -> None:
    common.lower_priority()
    races = pd.read_parquet(base.DATA / "races.parquet")
    finals = set(races.loc[(races["target"] == here.TARGET) & (races["date"] < end), "race_id"])
    table = tool_materials(kochi_runs(end), finals)
    table["horse_no"] = table["horse_no"].astype(int)
    table["is_target"] = table["race_id"].isin(finals)
    con = duckdb.connect()
    con.execute("set threads = 4")
    wide = con.execute(f"select race_id, horse_no, columns('^f_') from '{common.FEATURES.as_posix()}' where venue_code = '{here.KOCHI}' and race_date < '{end}'").df()
    table = table.merge(wide, on=["race_id", "horse_no"], how="left")
    for name in ABILITIES:
        part = pd.read_parquet(common.DATA / f"ability-{name}.parquet").rename(columns={"score": f"a_{name}"})
        table = table.merge(part, on=["race_id", "horse_no"], how="left")
        table[f"a_{name}_c"] = table[f"a_{name}"] - table.groupby("race_id")[f"a_{name}"].transform("mean")
    table = table.merge(pd.read_parquet(common.DATA / "new-materials.parquet"), on=["race_id", "horse_no"], how="left")
    table = table.merge(past_runs.materials(end), on=["race_id", "horse_no"], how="left")
    table = race_shape(table)
    table["race_date"] = table["race_date"].dt.strftime("%Y-%m-%d")
    table = table.sort_values(["race_date", "race_no", "horse_no"]).reset_index(drop=True)
    table.to_parquet(here.table_file(end), index=False, compression="zstd")
    print(f"{here.table_file(end).name}: {len(table):,} 行・{table['race_id'].nunique():,} レース・ファイナル {table.loc[table['is_target'], 'race_id'].nunique():,}・列 {table.shape[1]}")


def race_shape(table: pd.DataFrame) -> pd.DataFrame:
    """レースの形（逃げ・先行の頭数、単騎で逃げられそうか、近走の悪い馬がどれだけ集まったか）と、レースの中での比べ。"""
    race = table.groupby("race_id")
    table["s_front3"] = (table["g_c1_m3"] <= 0.25).astype(float).groupby(table["race_id"]).transform("sum")
    table["s_led5"] = (table["g_led_m5"] >= 0.2).astype(float).groupby(table["race_id"]).transform("sum")
    table["s_c1_rank"] = race["g_c1_m3"].rank(method="average")
    second = race["g_c1_m3"].transform(lambda v: v.nsmallest(2).iloc[-1] if v.notna().sum() >= 2 else float("nan"))
    lead = race["g_c1_m3"].transform("min")
    table["s_lone_gap"] = (second - lead).where(table["g_c1_m3"] == lead, lead - table["g_c1_m3"])
    table["s_placed_mean"] = race["g_placed_m5"].transform("mean")
    for name in ("g_fair_gap_m3", "g_fair_gap_best5", "g_loss_gap_m3", "g_beat_pop_m3"):
        table[f"{name}_c"] = table[name] - race[name].transform("mean")
        table[f"{name}_rk"] = race[name].rank(method="average")
    return table


if __name__ == "__main__":
    main()
