"""競馬場（地区）ごとに別のモデルを作るのと、全部まとめた1つのモデルとを比べる。作る期間と選ぶ期間。

    uv run python "research/地方の予想の作り直し/analysis/a17_venue_models.py" 12

- 比べるのは、買う時刻の 1 着の予想（材料の組 full）。地区ごとのモデルは、その地区のレースだけで学ぶ（3か月ごとに学び直す。木の本数は学ぶ行の数に合わせる）。
- 物差し: 勝ち馬の対数尤度（レースの中で合計 1 にそろえた確率。高いほど良い）と、B の決まり（勝つ確率 5% 以上・期待値 1.15 以上の単勝1点）の回収率。
  期待値に使うオッズの動きの予想は、どちらも全部まとめたモデルのもの。
- 「まぜる」= 2つの確率の平均。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/11-競馬場ごとのモデルの比べ.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a01_features  # noqa: E402
import a09_stage2  # noqa: E402
import a16_strategies  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

#: 何か月ごとに学び直すか。
STEP = 3
#: 地区のモデルを学ぶのに要る行の数（これより少ない間は、その地区の予想を作らない）。
MIN_ROWS = 5000
PLAN = a16_strategies.PLANS["B バランス型"]
HEAD = ["地区", "期間", "レース", "勝ち馬の対数尤度（まとめ）", "（地区ごと）", "（まぜる）", "B の回収率（まとめ）", "買ったレース", "B の回収率（地区ごと）", "買ったレース ", "B の回収率（まぜる）", "買ったレース  "]


def area_models(table: pd.DataFrame, features: list[str], trees: int, base_rows: int) -> pd.Series:
    """地区ごとのモデルの 1 着の予想（3か月ごとに、それより前のその地区のレースだけで学ぶ）。"""
    out = pd.Series(np.nan, index=table.index)
    usable = table["ran"] & table["known"] & table["final_odds"].notna()
    months = sorted(month for month in table["race_date"].str[:7].unique() if month >= a09_stage2.FIRST_MONTH)
    month_of = table["race_date"].str[:7]
    for area, group in table.groupby("area"):
        for at in range(0, len(months), STEP):
            block = months[at:at + STEP]
            train = group[usable.loc[group.index] & (group["race_date"] < f"{block[0]}-01")]
            test = group.index[month_of.loc[group.index].isin(block)]
            if len(train) < MIN_ROWS or not len(test):
                continue
            count = max(30, int(round(trees * (len(train) / base_rows) ** 0.5)))
            model = a09_stage2.fit(train, features, "won", count, 1)
            out.loc[test] = model.predict(table.loc[test, features])
        print(f"{area}: {int(out.loc[group.index].notna().sum()):,} 行に予想", flush=True)
    return out


def log_likelihood(part: pd.DataFrame, name: str) -> float:
    winners = part[(part["won"] == 1) & part["ran"]]
    return float(np.log(winners[name].clip(lower=1e-6)).mean())


def payback(part: pd.DataFrame, name: str) -> tuple[float, int]:
    """B の決まりの単勝1点の回収率（払戻は事実表の単勝の払戻。出走しなかった馬は返還として除く）と、買ったレースの数。"""
    value = part[name] * part["win"] * np.exp(part["drift_full"].clip(-1.5, 1.5))
    pool = part[(part[name] >= PLAN.p_min) & (value >= PLAN.ev_min)]
    chosen = pool.loc[value.loc[pool.index].groupby(pool["race_id"]).idxmax()]
    chosen = chosen[chosen["ran"]]
    if chosen.empty:
        return float("nan"), 0
    return float(chosen["win_payout"].fillna(0).sum() / (100 * len(chosen))), len(chosen)


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    table = frame.deck(offset, "作る＋選ぶ")
    # 学ぶ行は 2024-01 から要るので、期間の前の行も読む（予想を付けるのは 2024-07 から）
    full = pd.read_parquet(common.DATA / f"deck-K{offset}.parquet")
    full = full[full["race_date"] < common.TEST_FROM].reset_index(drop=True)
    full["venue_cat"] = full["venue_cat"].astype("float32")
    full["area"] = full["venue"].map(a01_features.AREA).fillna("ほか")
    features = a09_stage2.feature_sets(full)["full"]
    trees = a09_stage2.pilot_trees(full[full["ran"] & full["known"] & full["final_odds"].notna()], {}, offset)
    full["own"] = area_models(full, features, trees["won_full"], trees["_rows"])
    table = table.merge(full[["race_id", "horse_no", "own", "area"]], on=["race_id", "horse_no"], how="left")
    table = table[table["own"].notna() & table["won_full"].notna()].copy()
    table["p_common"] = frame.normalize_in_race(table, "won_full")
    table["p_area"] = frame.normalize_in_race(table, "own")
    table["p_blend"] = (table["p_common"] + table["p_area"]) / 2
    rows = []
    for area in [*sorted(table["area"].unique()), "全部"]:
        for period in ("作る", "選ぶ"):
            part = table[frame.period_mask(table["race_date"], period)]
            part = part if area == "全部" else part[part["area"] == area]
            if part.empty:
                continue
            cells = [area, period, f"{part['race_id'].nunique():,}", *[f"{log_likelihood(part, name):.4f}" for name in ("p_common", "p_area", "p_blend")]]
            for name in ("p_common", "p_area", "p_blend"):
                rate, count = payback(part, name)
                cells += [common.pct(rate), f"{count:,}"]
            rows.append(cells)
    out = [f"# 競馬場（地区）ごとのモデルと、まとめたモデルの比べ（発走 {offset} 分前）", "",
           "地区ごとのモデルは、その地区のレースだけで学んだ 1 着の予想。まとめたモデルは、全部の競馬場で学んだもの（競馬場は材料の1つ）。",
           "地区ごとの予想が作れたレース（学ぶ行が足りた期間）だけで比べる。最後の評価の期間（2026-04〜）は含めていない。", "", common.table(HEAD, rows), ""]
    (common.REPORTS / "11-競馬場ごとのモデルの比べ.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
