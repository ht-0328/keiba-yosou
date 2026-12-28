"""ばんえいの元データに、障害の通過・途中の時計・通過順が入っているかを、写しの全レースで数える（2026-03 まで）。

出力: reports/地方の4対象の予想/banei/01-元データの有無.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base  # noqa: E402
import common  # noqa: E402

OUT = base.REPORTS / "banei"
#: 平地では入っていて、ばんえいで障害や途中の時計の代わりになり得る列。
RACE_COLUMNS = ("前3ハロン", "前4ハロン", "後3ハロン", "後4ハロン", "障害マイルタイム", *[f"ラップタイム_{at:02d}" for at in range(1, 26)])
HORSE_COLUMNS = ("1コーナーでの順位", "2コーナーでの順位", "3コーナーでの順位", "4コーナーでの順位", "後3ハロンタイム", "後4ハロンタイム", "今回レース脚質判定", "着差コード",
                 "ブリンカー使用区分", "変更前負担重量", "マイニング予想走破タイム", "同着区分", "タイム差", "走破タイム", "入線順位", "馬体重", "負担重量", "増減差")


def main() -> None:
    common.lower_priority()
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads=4; SET memory_limit='4GB'")
    where = f"""WHERE "競馬場コード" = '83' AND "データ区分" = '7' AND "開催年" || "開催月日" < '{base.FINAL_FROM.replace("-", "")}'"""
    lines = ["# ばんえいの元データに何が入っているか（2026-03 まで。0 と空白でない値の割合）", ""]
    for table, columns in (("ra", RACE_COLUMNS), ("se", HORSE_COLUMNS)):
        picks = ", ".join(f"""avg(CASE WHEN trim(replace("{name}", '　', ' ')) = '' OR regexp_full_match("{name}", '[0 　]*') THEN 0 ELSE 1 END) AS "{name}" """ for name in columns)
        row = con.execute(f"SELECT count(*) AS n, {picks} FROM {table} {where}").df().iloc[0]
        lines += [f"## {table}（{int(row['n']):,} 行）", "", common.table(["列", "値のある割合"], [[name, common.pct(row[name], 2)] for name in columns]), ""]
    corner = con.execute("""SELECT count(*) FROM "ra__コーナー通過順位" WHERE "競馬場コード" = '83'""").fetchone()[0]
    lines += [f"コーナー通過順位の表: ばんえいの行は {corner} 行", ""]
    print("異常区分", con.execute(f'SELECT "異常区分コード", count(*) FROM se {where} GROUP BY 1 ORDER BY 1').fetchall())
    print("着差", con.execute(f'SELECT "着差コード", count(*) FROM se {where} GROUP BY 1 ORDER BY 2 DESC LIMIT 8').fetchall())
    for table in ("we", "wh", "jc", "av"):
        print(table, con.execute(f"""SELECT "開催年", count(*) FROM {table} WHERE "競馬場コード" = '83' GROUP BY 1 ORDER BY 1""").fetchall())
    (OUT / "01-元データの有無.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
