"""「市場からのずれ」を、上のクラスのダートのレース全部（中央・地方の重賞を含む）で学び、交流重賞で確かめる。

    python c10_shift.py          # 年ごとに学び直して、graded/data/shift.parquet に保存する

- 出発点を log(市場の確率) に固定し、材料が足す分だけを学ぶ（木は浅く、式は 0 へ強く引き戻す）。市場は確定オッズ（学ぶ側は過去だけ）。
- 比べるため、市場の割り引き（a × log 市場）だけのもの、交流重賞だけで学んだもの（c07）とも並べる。前の研究の地方共通モデル（transfer-K10-b5）も「選ぶ」の期間で並べる。
"""

from __future__ import annotations

import pandas as pd

import g_common as g
import g_models as m
import g_shift as shift
from g_common import common

from c07_blend_check import difference


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(g.DATA / "features.parquet")
    parts = []
    for year in range(2020, 2027):
        model = shift.model_of(year)
        part = table[(table["race_date"].str[:4] == str(year)) & (table["kind"] == "交流重賞") & table["ran"]]
        parts.append(shift.apply(model, part, "final_win").rename(columns={"p": "s_mean"}))
        print(year, pd.Series(model["beta"], index=shift.LINEAR).round(3).to_dict() if year in (2020, 2026) else "", flush=True)
    out = pd.concat(parts, ignore_index=True)
    old = pd.read_parquet(common.DATA / "transfer-K10-b5.parquet")
    out = out.merge(old[old["race_id"].isin(set(out["race_id"]))].rename(columns={"p_now": "old_now", "p_close": "old_close"}), on=["race_id", "horse_no"], how="left")
    out[["race_id", "race_date", "horse_no", "won", "ran", "finish", "final_win", "m", "s_mean", "old_now", "old_close"]].to_parquet(g.DATA / "shift.parquet", index=False)
    rows = []
    for name in ("s_mean", "old_now"):
        for period, first, end in (("作る", "2020-01-01", "2024-07-01"), ("選ぶ", "2024-07-01", g.RESEARCH_END)):
            some = out[out["race_date"].between(first, end, inclusive="left") & out[name].notna()]
            if not len(some):
                continue
            mean, low, high = difference(some, name, "m")
            rows.append([name, period, some["race_id"].nunique(), f"{m.score_line(some, 'm')[0]:.4f}", f"{m.score_line(some, name)[0]:.4f}", f"{mean:+.4f}", f"{low:+.4f}〜{high:+.4f}"])
    lines = ["# 市場からのずれを、上のクラス全部で学んだもの（確定オッズを出発点にした、勝ち馬の対数尤度）", "", common.table(["予想", "期間", "レース", "市場だけ", "足したあと", "差", "幅"], rows)]
    g.write(g.OUT / "06-ずれの学習.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
