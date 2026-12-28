"""交流重賞の一覧（年ごと）を作り、取りこぼし・混ざり・欠けを確かめる。出力は reports/…/graded/01-レースの一覧.md。"""

from __future__ import annotations

import pandas as pd

import g_common as g
from g_common import base, common

VENUE = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀"}
AGE = {"11": "2歳", "12": "3歳", "13": "3歳上", "14": "4歳上", "49": "3歳上"}
WEIGHT = {"1": "ハンデ", "2": "別定", "3": "馬齢", "4": "定量", "9": "未設定"}
GRADE = {"A": "JpnI・GI", "B": "JpnII", "C": "JpnIII"}
#: 写しに行そのものが無い開催（番組の上では行われたはずのもの）。
MISSING_DAYS = ["2024-10-01 大井の開催日が丸ごと写しに無い（レディスプレリュードの2024年分がここに当たる見込み）", "2024-09-03 盛岡は出馬表までで、結果・払戻・オッズが無い（不来方賞）"]


def runners(end: str) -> pd.DataFrame:
    facts = pd.read_parquet(common.FACTS, columns=["race_id", "race_date", "affiliation", "abnormal"])
    facts = facts[facts["race_date"] < end]
    jra = facts["affiliation"].isin(g.JRA_SIDE)
    ran = ~facts["abnormal"].isin(["1", "2", "3"])
    return pd.DataFrame({"race_id": facts["race_id"], "中央馬": jra & ran, "地方馬": ~jra & ran, "取消・除外": ~ran}).groupby("race_id").sum()


def build(end: str = g.RESEARCH_END) -> pd.DataFrame:
    races = g.graded_races(end, "2020-01-01").merge(runners(end), on="race_id", how="left")
    done = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    races["状態"] = ["行われた" if race in done else "中止・結果なし" for race in races["race_id"]]
    return races


def main() -> None:
    races = build()
    held = races[races["状態"] == "行われた"]
    count = races.assign(year=races["date"].str[:4]).pivot_table(index="year", columns="grade", values="race_id", aggfunc="size").fillna(0).astype(int)
    lines = ["# 交流重賞の一覧（作る＋選ぶの期間）", "", f"- 番組にある {len(races)} レースのうち、行われて結果があるのは {len(held)}。", *[f"- 写しの欠け: {text}" for text in MISSING_DAYS],
             "- 2024-08-12 盛岡 クラスターカップ・2024-08-29 佐賀 サマーチャンピオンは中止で、後日行われた分が別の行にある（二重ではない）。",
             f"- 中央馬が1頭も走らなかったレース: {int((held['中央馬'] == 0).sum())}。地方馬が1頭も走らなかったレース: {int((held['地方馬'] == 0).sum())}。", "",
             common.table(["年", *[GRADE[name] for name in count.columns], "計"], [[year, *row, sum(row)] for year, row in zip(count.index, count.to_numpy())]), ""]
    rows = [[row.date, VENUE[row.venue], row.race_no, row.name_, GRADE[row.grade], row.distance, AGE.get(row.age_code, row.age_code) + ("牝" if row.symbol[1] == "2" else ""), WEIGHT.get(row.weight_type, row.weight_type),
             row.starters, "－" if pd.isna(row.中央馬) else int(row.中央馬), row.状態] for row in races.rename(columns={"name": "name_"}).itertuples()]
    lines += [common.table(["日付", "競馬場", "R", "レース名", "格", "距離", "条件", "重量", "頭数", "中央馬", "状態"], rows)]
    g.write(g.OUT / "01-レースの一覧.md", lines)
    races.to_parquet(g.DATA / "races-list.parquet", index=False)
    print("\n".join(lines[:22]))
    print(held["中央馬"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
