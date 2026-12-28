"""複勝の上限: 確定の単勝・複勝オッズを知っていたとしたら、複勝でどこまで取れるか。

    uv run python "research/地方の予想の作り直し/analysis/a31_place_ceiling.py" 12

単勝（a11・a30）と組の券種（a27・a29）の上限に続けて、複勝でも同じことを数える。

- 上限の予想: 買う時刻の材料（a09 の full）に、確定の単勝オッズ・確定の複勝オッズ（下と上）を足して、3着以内を当てる。
  月 M のレースは、M の 1 日より前のレースだけで学ぶ。木の本数は 2024 年で学び 2025 年 1〜6 月で確かめた数。
- 期待値（上限）= 3着以内の確率 × 確定の複勝オッズの下。期待値（今の買い方）= 買う時刻の予想の3着以内の確率 × 買う時刻の複勝オッズの下。
- 8 頭以上のレースだけ（7 頭以下は複勝が 2 着までなので除く）。払戻は確定の複勝の払戻。
確定オッズは買う時刻には見えないので、上限は実際に買える成績ではない。最後の評価の期間は読まない。
出力は reports/地方の予想の作り直し/31-複勝の上限.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a09_stage2  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

EDGES = [0.0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 99.0]
FINAL = ["z_final_log_odds", "z_final_prob", "z_final_rank", "z_final_log_plo", "z_final_log_phi"]


def with_final(deck: pd.DataFrame) -> pd.DataFrame:
    """確定のオッズから作る材料（上限の予想だけが使う）。"""
    deck = deck.copy()
    inverse = (1.0 / deck["final_odds"]).where(deck["final_odds"] > 0)
    deck["z_final_log_odds"] = np.log(deck["final_odds"].where(deck["final_odds"] > 0))
    deck["z_final_prob"] = inverse / inverse.groupby(deck["race_id"]).transform("sum")
    deck["z_final_rank"] = deck.groupby("race_id")["final_odds"].rank(method="first")
    deck["z_final_log_plo"] = np.log(deck["final_plo"].where(deck["final_plo"] > 0))
    deck["z_final_log_phi"] = np.log(deck["final_phi"].where(deck["final_phi"] > 0))
    return deck


def predict(offset: int) -> pd.DataFrame:
    deck, sets, _ = a09_stage2.load(offset)
    deck = with_final(deck[deck["race_date"] < common.TEST_FROM])
    usable = deck[deck["ran"] & deck["known"] & deck["final_odds"].notna()]
    features = sets["full"] + FINAL
    early = usable[usable["race_date"] < a09_stage2.PILOT_TRAIN_UNTIL]
    check = usable[(usable["race_date"] >= a09_stage2.PILOT_TRAIN_UNTIL) & (usable["race_date"] < a09_stage2.PILOT_VALID_UNTIL)]
    pilot = a09_stage2.fit(early, features, "top3", 2000, 1, check)
    trees = int(pilot.best_iteration or pilot.current_iteration())
    print(f"木の本数 {trees}", flush=True)
    months = sorted(month for month in deck["race_date"].str[:7].unique() if month >= a09_stage2.FIRST_MONTH)
    month_of = deck["race_date"].str[:7]
    deck["p_ceiling"] = np.nan
    started = time.perf_counter()
    for month in months:
        train = usable[usable["race_date"] < f"{month}-01"]
        model = a09_stage2.fit(train, features, "top3", max(30, int(round(trees * (len(train) / len(early)) ** 0.5))), 1)
        test = month_of == month
        deck.loc[test, "p_ceiling"] = model.predict(deck.loc[test, features])
        print(f"{month}: 学ぶ {len(train):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return deck.loc[deck["p_ceiling"].notna(), ["race_id", "horse_no", "p_ceiling"]]


def band_rows(table: pd.DataFrame, name: str) -> list[list[object]]:
    rows = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        cells: list[object] = [f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜"]
        for period in ("作る", "選ぶ"):
            part = table[frame.period_mask(table["race_date"], period) & (table[name] >= low) & (table[name] < high)]
            if part.empty:
                cells += ["－", "－", "－", "－"]
                continue
            paid = part["place_payout"].fillna(0) / 100.0
            top5 = paid.nlargest(5).sum()
            cells += [f"{len(part):,}", common.pct((paid > 0).mean()), common.pct(paid.mean()), common.pct((paid.sum() - top5) / max(len(part) - 5, 1))]
        rows.append(cells)
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    path = common.DATA / f"place-ceiling-K{offset}.parquet"
    if not path.exists() or "--refit" in sys.argv:
        predict(offset).to_parquet(path, index=False)
    table = frame.deck(offset, "作る＋選ぶ").merge(pd.read_parquet(path), on=["race_id", "horse_no"], how="left")
    table = table[(table["m_field"] >= 8) & table["ran"]].copy()
    table["p_ceiling"] = frame.normalize_in_race(table.assign(p_ceiling=table["p_ceiling"].fillna(1e-6)), "p_ceiling", 3.0)
    table["p_now"] = frame.normalize_in_race(table, "top3_full", 3.0)
    table["ev_ceiling"] = table["p_ceiling"] * table["final_plo"]
    table["ev_now"] = table["p_now"] * table["plo"]
    table["ev_odds_only"] = table["p_now"] * table["final_plo"]          # 切り分け: 確率は買う時刻の予想のまま、オッズだけ確定
    table["ev_prob_only"] = table["p_ceiling"] * table["plo"]          # 切り分け: オッズは買う時刻のまま、確率だけ確定オッズを知っていた予想
    head = ["期待値の帯"] + [f"{period}期間の{item}" for period in ("作る", "選ぶ") for item in ("点数", "的中率", "回収率", "上位5件を除く")]
    out = [f"# 複勝の上限（発走 {offset} 分前）", "",
           "8 頭以上のレースの、出走した馬。払戻は確定の複勝の払戻。最後の評価の期間は含めていない。", "",
           "## 上限: 確定の単勝・複勝オッズも知っていた予想の3着以内の確率 × 確定の複勝オッズの下（実際には買えない）", "",
           common.table(head, band_rows(table[table["final_plo"] > 0], "ev_ceiling")), "",
           "## 切り分け 1: 買う時刻の予想の確率 × 確定の複勝オッズの下（確定の複勝オッズだけ知っていた場合）", "",
           common.table(head, band_rows(table[table["final_plo"] > 0], "ev_odds_only")), "",
           "## 切り分け 2: 確定オッズも知っていた予想の確率 × 買う時刻の複勝オッズの下（確率だけ良くなった場合）", "",
           common.table(head, band_rows(table[table["plo"] > 0], "ev_prob_only")), "",
           "## 今の買い方: 買う時刻の予想の3着以内の確率 × 買う時刻の複勝オッズの下", "", common.table(head, band_rows(table[table["plo"] > 0], "ev_now")), ""]
    (common.REPORTS / "31-複勝の上限.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
