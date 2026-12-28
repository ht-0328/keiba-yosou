"""最後の評価の前の点検: 最後の期間のファイナルに要る表が、そろっているか。件数・欠けの割合・日付だけを数える（着順・払戻・オッズの値は読まない。門は開けない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k05_final_ready.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import common  # noqa: E402
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

FACT_COLUMNS = ("horse_no", "frame_no", "class_order", "condition_order", "carried", "body_weight", "weight_change", "age", "interval_days", "jockey_code", "trainer_code", "jockey_change", "prev_finish", "runs_before", "distance_m", "field_size")
RESULT_COLUMNS = ("finish", "win_odds", "finish_time", "corner4", "first_corner_rank", "last3f", "time_diff", "popularity")


def main() -> None:
    base, here = replay.base, replay.here
    con = duckdb.connect()
    con.execute("set threads = 4")
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "venue", "race_no", "target", "stage", "post_time", "subtitle"])
    first, end = base.PERIODS[here.TARGET]["最後"]
    finals = races[(races["target"] == here.TARGET) & (races["date"] >= first) & (races["date"] < end)]
    days = races[(races["venue"] == here.KOCHI) & (races["date"] >= first) & (races["date"] < end)]["date"].nunique()
    print(f"最後の期間のファイナル {len(finals)}・高知の開催日 {days}・最後の日 {finals['date'].max()}・中止 {int((finals['stage'] == '9').sum())}・一発逆転でない番組 {int((~finals['subtitle'].fillna('').str.contains('一発逆転')).sum())}")
    con.register("finals", finals[["race_id", "date"]])
    for name in ("payouts", "sold", "entries"):
        found = con.execute(f"select count(distinct race_id) from '{(base.DATA / f'{name}.parquet').as_posix()}' semi join finals using (race_id)").fetchone()[0]
        print(f"{name}: ある {found} レース")
    for spec in ("0B41",):
        raw = con.execute(f"select which, race_id, date, minutes_before from '{(base.DATA / f'raw-{spec}-最後.parquet').as_posix()}' join finals using (race_id) where which in ('K14', 'K12')").df()
        for which, part in raw.groupby("which"):
            age = part["minutes_before"] - int(which[1:])
            print(f"{spec} {which}: 断面のある {part['race_id'].nunique()}・古い（{base.STALE_MINUTES} 分超） {int((age > base.STALE_MINUTES).sum())}・無い日 {sorted(set(finals['date']) - set(part['date']))}・古い日 {part.loc[age > base.STALE_MINUTES, 'date'].tolist()}・断面の古さの最大 {age[age <= base.STALE_MINUTES].max():.0f} 分")
    for title, path in {"事実表": common.FACTS, "中央の事実表": base.DATA / "facts-jra.parquet", "特徴量": common.FEATURES}.items():
        print(title, "最後の日", con.execute(f"select max(race_date) from '{path.as_posix()}'").fetchone()[0])
    facts = f"'{common.FACTS.as_posix()}'"
    print("事実表にあるファイナル", con.execute(f"select count(distinct race_id) from {facts} semi join finals using (race_id)").fetchone()[0], "無い日", con.execute(f"select date from finals anti join {facts} using (race_id) order by date").df()["date"].tolist())
    parts = {"選ぶ": ("2024-07-01", "2026-04-01"), "最後": (first, end)}
    rows = {name: con.execute(f"select {', '.join(f'avg(({c} is null)::int) as {c}' for c in (*FACT_COLUMNS, *RESULT_COLUMNS))} from {facts} where venue_code = '{here.KOCHI}' and ran and race_date >= '{a}' and race_date < '{b}'").df().iloc[0] for name, (a, b) in parts.items()}
    print("高知の全レース・列の欠けの割合\n", pd.DataFrame(rows).round(4).to_string())
    print("月ごとの高知の行数\n", con.execute(f"select substr(race_date, 1, 7) as month, count(distinct race_date) as days, count(distinct race_id) as races, count(*) as horses, avg((finish is null)::int) as no_finish from {facts} where venue_code = '{here.KOCHI}' and race_date >= '2026-01-01' group by 1 order by 1").df().round(3).to_string())
    for name in ("lgb_win", "lgb_top3", "lgb_rank"):
        path = (common.DATA / f"ability-{name}.parquet").as_posix()
        found = con.execute(f"select count(distinct a.race_id), count(*), avg((score is null)::int) from '{path}' a semi join finals using (race_id)").fetchone()
        print(f"能力 {name}: {found[0]} レース・{found[1]} 頭・空 {found[2]}")
    wide = con.execute(f"select * from '{common.FEATURES.as_posix()}' where venue_code = '{here.KOCHI}' and race_date >= '2024-07-01'").df()
    late = wide["race_date"].astype(str) >= first
    names = [name for name in wide if name.startswith("f_")]
    gap = wide.loc[late, names].isna().mean() - wide.loc[~late, names].isna().mean()
    print("能力の材料のうち、欠けが選ぶの期間より 5 点以上増えた列", gap[gap > 0.05].round(3).to_dict())


if __name__ == "__main__":
    main()
