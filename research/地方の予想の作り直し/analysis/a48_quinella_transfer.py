"""馬連の票も使って学びを移す: 「単勝と馬連の両方から見た市場」からのずれを確定オッズのある長い期間で学び、発走前の単勝と馬連に当てはめる。

    uv run python "research/地方の予想の作り直し/analysis/a48_quinella_transfer.py" extract <地方の元DB の写し>   # 2019〜2023 年の馬連の確定オッズ
    uv run python "research/地方の予想の作り直し/analysis/a48_quinella_transfer.py" strength                      # 馬連から読む勝つ確率（2019 年〜）
    uv run python "research/地方の予想の作り直し/analysis/a48_quinella_transfer.py" predict 12                    # 発走 12 分前の単勝と馬連に当てる

- 確定の馬連は、学ぶ側（結果の出た過去のレース）だけに使う。当てる側には、発走前に見えていた馬連（a44 の data/live-strength-K<K>.parquet）だけを入れる。
- 市場の見方: log(単勝の確率) と log(馬連から読む確率 ÷ 単勝の確率) の足し算を、レースの中で確率にする。重みは当てる年より前のレースだけで決める。
  これを、a32（学びを移した予想）の「市場」と差し替える。木の形・本数・年ごとの区切りは a32 と同じで、選び直さない。
- 発走前の馬連が無い馬は、ずれを 0（情報なし）と見る。
最後の評価の期間は、取り出さない・当てない。出力は data/transfer-quinella-K<K>.parquet（race_id・horse_no・p_quinella）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a08_deck  # noqa: E402,F401
import a21_softmax  # noqa: E402
import a30_teacher_full as teacher  # noqa: E402
import a32_transfer as transfer  # noqa: E402
import a36_teacher_variants as variants  # noqa: E402
import a43_final_pools as final_pools  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import pools  # noqa: E402

FIRST, EARLY_END = "2019-01-01", "2024-01-01"
EARLY_ODDS = common.DATA / "final-odds-馬連-2019-2023.parquet"
STRENGTH = common.DATA / "final-quinella-2019.parquet"
BATCH = 1000
LIMIT = 2.0          # ずれ（log）の上下の限り。a44 と同じ
SEEDS = tuple(f"s{seed}" for seed in variants.SEEDS)


def extract(database: str) -> None:
    import duckdb

    import a26_final_odds as final_odds

    sql = final_odds.query("o2__馬連オッズ", "オッズ", 2)
    first, end = frame.PERIODS["作る＋選ぶ"]
    for old, new in ((first, FIRST), (end, EARLY_END)):
        assert final_odds.day(old) in sql
        sql = sql.replace(final_odds.day(old), final_odds.day(new))
    con = duckdb.connect(database, read_only=True)
    con.execute("SET threads = 4")
    con.execute(f"COPY ({sql}) TO '{EARLY_ODDS.as_posix()}' (FORMAT PARQUET)")
    print(con.execute(f"SELECT substr(race_id, 1, 4), count(DISTINCT race_id), count(*) FROM '{EARLY_ODDS.as_posix()}' GROUP BY 1 ORDER BY 1").fetchall(), flush=True)


def strength() -> None:
    """確定の馬連から読む勝つ確率（出走した馬だけ）。2024 年からは a43 が作ったものをそのまま使う。"""
    table = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "race_date", "ran", "win_odds"], filters=[("year", ">=", 2019)])
    table = table[table["ran"] & (table["win_odds"] > 0) & (table["horse_no"] <= final_pools.HORSES) & (table["race_date"] < EARLY_END)].copy()
    inverse = 1.0 / table["win_odds"]
    table["m"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    odds = pd.read_parquet(EARLY_ODDS).sort_values("race_id").reset_index(drop=True)
    names, ids, parts, started = odds["race_id"].to_numpy(), sorted(table["race_id"].unique()), [], time.perf_counter()
    for start in range(0, len(ids), BATCH):
        some = ids[start:start + BATCH]
        m = final_pools.grid(table[table["race_id"].isin(some)], some, "m")
        low, high = np.searchsorted(names, some[0]), np.searchsorted(names, some[-1], side="right")
        cube = final_pools.ticket_grid(odds.iloc[low:high], some, 2)
        found = pools.strength_from_pairs(cube, m)
        found = np.where(np.isfinite(cube).any(axis=(1, 2))[:, None], found, np.nan)
        row, column = np.nonzero(m > 0)
        parts.append(pd.DataFrame({"race_id": np.array(some)[row], "horse_no": column + 1, "q_quinella": found[row, column]}))
    print(f"{len(ids):,} レース（{time.perf_counter() - started:.0f} 秒）", flush=True)
    late = pd.read_parquet(common.DATA / "final-strength.parquet", columns=["race_id", "horse_no", "q_quinella"])
    pd.concat([*parts, late], ignore_index=True).drop_duplicates(["race_id", "horse_no"]).to_parquet(STRENGTH, index=False)


def gap(q: pd.Series, m: pd.Series) -> np.ndarray:
    """馬連から読む確率と単勝の確率のずれ（log）。分からない所は 0。"""
    return np.clip(np.nan_to_num(np.log((q.where(q > 1e-6) / m).to_numpy(float))), -LIMIT, LIMIT)


def blended(table: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """市場の材料を「単勝と馬連の両方から見た市場」に差し替える（単勝だけの市場と、ずれは別の材料に残す）。レースの順に並んでいること。"""
    out = table.copy()
    out["x_win_log"], out["x_gap"] = out["m_log_prob"], table["gap"]
    p = a21_softmax.group_softmax(np.column_stack([out["m_log_prob"], out["gap"]]) @ weights, a21_softmax.race_starts(out["race_id"]))
    out["m_prob"], out["m_log_prob"] = p, np.log(np.clip(p, 1e-9, None))
    groups = out.groupby("race_id")["m_prob"]
    out["m_rank"], out["m_top1"] = groups.rank(ascending=False, method="first"), groups.transform("max")
    out["m_entropy"] = (-(out["m_prob"] * out["m_log_prob"])).groupby(out["race_id"]).transform("sum")
    return out


def market_weights(past: pd.DataFrame) -> np.ndarray:
    x = np.column_stack([past["m_log_prob"].to_numpy(float), past["gap"].to_numpy(float)])
    return final_pools.fit(x, past["won"].to_numpy(float), a21_softmax.race_starts(past["race_id"]))


def predict(offset: int) -> pd.DataFrame:
    started = time.perf_counter()
    train, features = teacher.load(frame.PERIODS["作る＋選ぶ"][1])
    train = train.merge(pd.read_parquet(STRENGTH), on=["race_id", "horse_no"], how="left")
    train["gap"] = gap(train["q_quinella"], train["m_prob"])
    rows = transfer.apply_rows(offset, [name for name in features if name.startswith("f_")])
    live = pd.read_parquet(common.DATA / f"live-strength-K{offset}.parquet", columns=["race_id", "horse_no", "g_quinella"])
    rows = rows.merge(live, on=["race_id", "horse_no"], how="left").rename(columns={"g_quinella": "gap"})
    rows["gap"], rows["p_quinella"] = rows["gap"].fillna(0.0), np.nan
    names, base_rows = [*features, "x_win_log", "x_gap"], int((train["year"] <= transfer.BASE_ROWS_YEARS).sum())
    for first, end in transfer.blocks(rows, False):
        past = train[train["race_date"] < first].reset_index(drop=True)
        weights = market_weights(past)
        part = transfer.with_market(rows[(rows["race_date"] >= first) & (rows["race_date"] < end)], "close")
        part = blended(part[part["m_log_prob"].notna()], weights)
        past, trees, total = blended(past, weights), max(30, int(round(transfer.BEST_TREES * (len(past) / base_rows) ** 0.5))), np.zeros(len(part))
        for seed in SEEDS:
            overrides, _, half_life = variants.SHAPES[seed]
            total += variants.fit(past, names, trees, overrides, half_life).predict(part[names], raw_score=True)
        rows.loc[part.index, "p_quinella"] = a21_softmax.group_softmax(total / len(SEEDS) + part["m_log_prob"].to_numpy(float), a21_softmax.race_starts(part["race_id"]))
        print(f"{first}〜: 市場の重み 単勝 {weights[0]:.2f}・馬連のずれ {weights[1]:.2f}（{len(past):,} 行・{time.perf_counter() - started:.0f} 秒）", flush=True)
    return rows[["race_id", "horse_no", "gap", "p_quinella"]]


def main() -> None:
    common.lower_priority()
    step = sys.argv[1]
    if step == "extract":
        extract(sys.argv[2])
    elif step == "strength":
        strength()
    else:
        offset = int(sys.argv[2])
        predict(offset).to_parquet(common.DATA / f"transfer-quinella-K{offset}.parquet", index=False)


if __name__ == "__main__":
    main()
