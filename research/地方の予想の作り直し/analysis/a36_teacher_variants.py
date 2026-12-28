"""上限の予想（a30）の作り方を変えて比べる: 乱数の種を変えた平均・木の形・学ぶ速さ・近い年を重くする・市場からのずれを縮める。

    uv run python "research/地方の予想の作り直し/analysis/a36_teacher_variants.py" 2022 2023          # 形を選ぶ（作る期間より前の年だけ）
    uv run python "research/地方の予想の作り直し/analysis/a36_teacher_variants.py" 2024 2025 2026     # 選んだあとで、後の年にも当てる

学びを移した予想（a32）の成績は、上限の予想（確定オッズを知っていた場合）より良くはならない。そこで、上限の予想そのものを強くできるかを確かめる。
- 形を選ぶのは 2022〜2023 年（作る期間・選ぶ期間・最後の評価の期間のどれとも重ならない）。後の年の成績では選ばない。
- 年 Y のレースは、Y より前の年（2019 年〜）だけで学んだモデルで当てる。木の本数は a30 と同じ決め方。
- 物差し: 勝ち馬の対数尤度と、単勝1点（勝つ確率 5% 以上で期待値がいちばん高い馬）を期待値の高い順に 10%・20% のレースで買ったときの回収率。
確定オッズは買う時刻には見えないので、実際に買える成績ではない（上限）。最後の評価の期間（2026-04〜）は読まない。
出力は data/teacher-variants-<年>.parquet と reports/地方の予想の作り直し/36-上限の予想の作り方の比べ.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a30_teacher_full as teacher  # noqa: E402
import common  # noqa: E402

BEST_TREES = 250          # a30 が 2019〜2020 年で学び 2021 年で確かめて選んだ数
BASE_YEAR = 2020
SEEDS = (1, 2, 3, 4, 5)
# 名前: (上書きする設定, 木の本数の倍率, 近い年を重くする半減期（年。0 は重みなし）)
SHAPES = {
    **{f"s{seed}": ({"seed": seed}, 1.0, 0.0) for seed in SEEDS},
    "leaves31": ({"num_leaves": 31, "min_data_in_leaf": 200}, 1.0, 0.0),
    "slow": ({"learning_rate": 0.025}, 2.0, 0.0),
    "recent": ({}, 1.0, 2.0),
}
# 比べる予想: 名前 → 平均する形
BLENDS = {
    "今の形（種 1）": ("s1",),
    "種 3 つの平均": ("s1", "s2", "s3"),
    "種 5 つの平均": tuple(f"s{seed}" for seed in SEEDS),
    "葉を増やす": ("leaves31",),
    "ゆっくり学ぶ": ("slow",),
    "近い年を重く": ("recent",),
    "全部の平均": tuple(SHAPES),
}
SHRINKS = (0.5, 0.75, 1.0)
RATES = (0.10, 0.20)
P_MIN = 0.05


def fit(train: pd.DataFrame, features: list[str], trees: int, overrides: dict[str, object], half_life: float) -> lgb.Booster:
    """a30 と同じ学び方（確定の市場の対数確率が出発点・レースの中の勝ち馬を当てる）。設定の上書きと、年の重みを付けられる。"""
    offset = train["m_log_prob"].to_numpy(dtype=float)
    starts = a21_softmax.race_starts(train["race_id"])
    label = train["won"].to_numpy(dtype=float)
    weight = np.ones(len(train)) if half_life <= 0 else 0.5 ** ((train["year"].max() - train["year"].to_numpy(dtype=float)) / half_life)

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = a21_softmax.group_softmax(preds + offset, starts)
        return (p - label) * weight, np.maximum(p * (1.0 - p), 1e-6) * weight

    return lgb.train(dict(teacher.PARAMS, objective=objective, **overrides), lgb.Dataset(train[features], label), num_boost_round=trees)


def raw_scores(table: pd.DataFrame, features: list[str], year: int) -> pd.DataFrame:
    """``year`` のレースの、形ごとの「市場からのずれ」（木の出力）。学ぶのは ``year`` より前の年だけ。"""
    started = time.perf_counter()
    train, part = table[table["year"] < year], table[table["year"] == year]
    base_rows = int((table["year"] <= BASE_YEAR).sum())
    out = part[["race_id", "horse_no"]].copy()
    for name, (overrides, scale, half_life) in SHAPES.items():
        trees = max(30, int(round(BEST_TREES * scale * (len(train) / base_rows) ** 0.5)))
        out[name] = fit(train, features, trees, overrides, half_life).predict(part[features], raw_score=True)
        print(f"{year} {name}: 木 {trees} 本（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return out


def probability(part: pd.DataFrame, names: tuple[str, ...], shrink: float) -> np.ndarray:
    """形の平均のずれを ``shrink`` 倍して市場の対数確率に足し、レースの中で確率にする。``part`` はレースの順に並んでいること。"""
    raw = part[list(names)].mean(axis=1).to_numpy(dtype=float) * shrink
    return a21_softmax.group_softmax(raw + part["m_log_prob"].to_numpy(dtype=float), a21_softmax.race_starts(part["race_id"]))


def measure(part: pd.DataFrame, p: np.ndarray) -> list[str]:
    """勝ち馬の対数尤度と、購入率ごとの的中率・回収率・上位5件を除いた回収率。"""
    work = part.assign(pw=p, ev=p * part["win_odds"].to_numpy(dtype=float))
    cells = [f"{float(np.log(np.clip(work.loc[work['won'] == 1, 'pw'], 1e-6, None)).mean()):.4f}"]
    pool = work[work["pw"] >= P_MIN]
    best = pool.loc[pool.groupby("race_id")["ev"].idxmax()]
    races = work["race_id"].nunique()
    for rate in RATES:
        chosen = best.nlargest(max(6, int(round(races * rate))), "ev")
        paid = chosen["win_payout"].fillna(0) / 100.0
        cells += [f"{chosen['ev'].min():.2f}", common.pct((paid > 0).mean()), common.pct(paid.mean()), common.pct((paid.sum() - paid.nlargest(5).sum()) / (len(chosen) - 5))]
    return cells


def report(table: pd.DataFrame, years: list[int]) -> list[str]:
    """年ごとと、全部の年を合わせた成績の表。"""
    head = ["予想", "ずれの倍率", "対数尤度", *[f"{rate:.0%} の{what}" for rate in RATES for what in ("線", "的中率", "回収率", "上位5件を除く")]]
    out = []
    spans = {f"{years[0]}〜{years[-1]} 年": years, **({f"{year} 年": [year] for year in years} if len(years) > 1 else {})}
    for title, span in spans.items():
        part = table[table["year"].isin(span)]
        rows = [["確定の市場", "－", f"{teacher.log_likelihood(part, 'm_prob'):.4f}", *["－"] * (4 * len(RATES))]]
        for name, names in BLENDS.items():
            rows += [[name, f"{shrink:.2f}", *measure(part, probability(part, names, shrink))] for shrink in SHRINKS]
        out += [f"## {title}（{part['race_id'].nunique():,} レース）", "", common.table(head, rows), ""]
    return out


def main() -> None:
    common.lower_priority()
    years = [int(arg) for arg in sys.argv[1:] if arg.isdigit()] or [2022, 2023]
    table, features = teacher.load()
    pieces = []
    for year in years:
        path = common.DATA / f"teacher-variants-{year}.parquet"
        if not path.exists() or "--refit" in sys.argv:
            raw_scores(table, features, year).to_parquet(path, index=False)
        pieces.append(pd.read_parquet(path))
    keep = ["race_id", "horse_no", "race_date", "year", "won", "win_odds", "win_payout", "m_prob", "m_log_prob"]
    done = table[keep].merge(pd.concat(pieces), on=["race_id", "horse_no"]).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    out = ["# 上限の予想の作り方の比べ（単勝・確定オッズが分かっていた場合）", "",
           "確定の市場の確率を出発点に材料を全部足す予想（a30）の、作り方を変えて比べた。年 Y のレースは Y より前の年だけで学んだモデルで当てる。",
           "単勝1点（勝つ確率 5% 以上で期待値がいちばん高い馬）を、期待値の高い順にレースの 10%・20% で買ったときの成績。",
           "**実際に買える成績ではない（上限）**。形を選ぶのは 2022〜2023 年だけ。最後の評価の期間（2026-04〜）は含めていない。", "",
           *report(done, years)]
    name = "36-上限の予想の作り方の比べ" + ("" if years[0] <= 2023 else "（後の年）")
    (common.REPORTS / f"{name}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
