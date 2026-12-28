"""材料の表（data/features.parquet・data/groups.json）を作る。引数に「最後」を付けると、門を開けたあとだけ、最後の評価の期間まで作る。"""

from __future__ import annotations

import json
import sys

import pandas as pd

import runs
import common
import features


def make(period: str = "作る＋選ぶ") -> pd.DataFrame:
    table = runs.confirmed(period)
    seen = pd.concat([runs.visible(name, 14) for name in (["作る＋選ぶ", "最後"] if period == "最後" else ["作る＋選ぶ"])])
    present = pd.Series(pd.MultiIndex.from_frame(table[["rid", "umaban"]].astype({"umaban": int})).isin(pd.MultiIndex.from_frame(seen[["race_id", "horse_no"]].astype({"horse_no": int}))), index=table.index)
    out, groups = features.build(table, present)
    suffix = "-最後" if period == "最後" else ""
    runs.DATA.mkdir(parents=True, exist_ok=True)
    out.to_parquet(runs.DATA / f"features{suffix}.parquet", index=False)
    (runs.DATA / "groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    common.lower_priority()
    result = make(sys.argv[1] if len(sys.argv) > 1 else "作る＋選ぶ")
    groups = json.loads((runs.DATA / "groups.json").read_text(encoding="utf-8"))
    print(len(result), result["race_id"].nunique(), result["date"].max(), {name: len(some) for name, some in groups.items()})
    names = [name for some in groups.values() for name in some]
    print(result[names].isna().mean().sort_values(ascending=False).head(15).round(3).to_string())
    print(result["level"].describe().to_string(), result.loc[result["level"].isna(), "cond_name"].value_counts().head(8).to_string())
    print(result.groupby(result["date"].dt.year)[["index", "day_speed", "stop"]].mean().round(3).to_string())
