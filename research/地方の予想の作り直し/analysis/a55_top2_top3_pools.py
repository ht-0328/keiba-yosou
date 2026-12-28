"""連対率（2着以内）と3着以内率で、どの券種の票が情報を足すか。複勝が安く見ている馬を買うとどこまで届くか。

    uv run python "research/地方の予想の作り直し/analysis/a55_top2_top3_pools.py" final     # 確定オッズ（参考。実際には買えない）
    uv run python "research/地方の予想の作り直し/analysis/a55_top2_top3_pools.py" live 12   # 発走 12 分前に本当に見えていたオッズだけ

- 出発点の予想（final: 確定の単勝＋材料を全部／live: 学びを移した予想）と、券種ごとに読んだ強さから、2着以内・3着以内の確率を作る（ハーヴィルの式）。
- 式: 確率の対数（ロジット）に、券種との差を足し算する。重みは作る期間で決め、選ぶ期間にそのまま当てる。物差しは1頭ごとの当たり具合の差を、レースごとに足して ÷ 標準誤差。
- 複勝の買い方: 8 頭以上のレースで、期待値 = 3着以内の確率 × 複勝オッズの下（live では a33 の「動き」を掛けたもの）がいちばん高い馬を1点。線は作る期間で購入率 10・20・30% になる値。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/55-連対率と3着以内率の比べ-<final か K>.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a43_final_pools as final_pools  # noqa: E402
import a50_pool_ceiling as ceiling  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import pools  # noqa: E402
import raw_odds  # noqa: E402

RATES = (0.10, 0.20, 0.30)
FINAL = {"複勝": "q_place", "枠連": "q_bracket", "馬連": "q_quinella", "ワイド": "q_wide", "馬単": "q_exacta", "3連複": "q_trio", "3連単": "q_trifecta"}
LIVE = {"複勝": "q_place", "枠連": "q_bracket", "馬連": "q_quinella"}
BATCH = 2000


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def chances(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """馬ごとの強さ ``name`` から、2着以内・3着以内の確率（どの馬の強さも分からないレースは空）。"""
    ids, out = list(table["race_id"].drop_duplicates()), np.full((len(table), 2), np.nan)
    row_of, horse = pd.Index(ids).get_indexer(table["race_id"]), table["horse_no"].to_numpy(int) - 1
    values = np.zeros((len(ids), final_pools.HORSES))
    values[row_of, horse] = table[name].fillna(0.0).to_numpy(float)
    known = np.zeros(len(ids), dtype=bool)
    known[row_of[table[name].notna().to_numpy()]] = True
    for start in range(0, len(ids), BATCH):
        block = values[start:start + BATCH]
        block = block / np.clip(block.sum(axis=1, keepdims=True), 1e-9, None)
        top2, top3 = (pools.place(block, np.full(len(block), paid)) for paid in (2, 3))
        some = (row_of >= start) & (row_of < start + BATCH)
        out[some, 0], out[some, 1] = top2[row_of[some] - start, horse[some]], top3[row_of[some] - start, horse[some]]
    out[~known[row_of]] = np.nan
    return pd.DataFrame(out, columns=["top2", "top3"], index=table.index)


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1.0, rounds: int = 12) -> np.ndarray:
    """ロジットの足し算の重み（切片つき。ニュートン法）。"""
    x = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(x.shape[1])
    weights[1] = 1.0
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-(x @ weights)))
        shrink = np.concatenate([[0.0, 0.0], weights[2:]])
        weights += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(x.shape[1]), x.T @ (y - p) - ridge * shrink)
    return weights


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(x)), x]) @ weights)))


def load_final() -> pd.DataFrame:
    table = ceiling.load()
    raws = pd.read_parquet(common.DATA / "raw-0B41.parquet", filters=[("which", "==", "final")]).drop_duplicates("race_id", keep="last")
    low = raw_odds.parse_o1(raws["raw"])["place_low"]
    row, column = np.nonzero(np.isfinite(low))
    place = pd.DataFrame({"race_id": raws["race_id"].to_numpy()[row], "horse_no": column + 1, "place_odds": low[row, column]})
    return table.merge(place, on=["race_id", "horse_no"], how="left").rename(columns={"p0": "start"})


def load_live(offset: int) -> pd.DataFrame:
    table = frame.deck(offset, "作る＋選ぶ")
    live = pd.read_parquet(common.DATA / f"live-strength-K{offset}.parquet", columns=["race_id", "horse_no", *LIVE.values()])
    moved = pd.read_parquet(common.DATA / f"transfer-K{offset}-b5.parquet")[["race_id", "horse_no", "p_close"]]
    move = pd.read_parquet(common.DATA / f"place-value-K{offset}.parquet")
    table = table.merge(live, on=["race_id", "horse_no"], how="inner").merge(moved, on=["race_id", "horse_no"], how="left").merge(move, on=["race_id", "horse_no"], how="left", suffixes=("", "_pv"))
    table["start"] = frame.normalize_in_race(table.assign(p_close=table["p_close"].fillna(1e-6)), "p_close")
    table["place_odds"] = table["plo"] * np.exp(table["move"].fillna(0.0))
    return table[table["ran"] & (table["horse_no"] <= final_pools.HORSES)].copy()


def main() -> None:
    common.lower_priority()
    mode, offset = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
    table, names = (load_final(), FINAL) if mode == "final" else (load_live(offset), LIVE)
    names = {title: name for title, name in names.items() if table[name].notna().any()}
    features = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "finish", "place_payout"], filters=[("year", ">=", 2024)])
    table = table.drop(columns=[name for name in ("finish", "place_payout") if name in table]).merge(features, on=["race_id", "horse_no"], how="left")
    table = table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    table = table[table.groupby("race_id")["horse_no"].transform("size") >= 8].reset_index(drop=True)
    starts = chances(table, "start")
    for goal in ("top2", "top3"):
        table[f"base_{goal}"] = logit(starts[goal].to_numpy())
        table[f"y_{goal}"] = ((table["finish"] >= 1) & (table["finish"] <= int(goal[3]))).astype(float)
    for title, name in names.items():
        found = chances(table, name)
        for goal in ("top2", "top3"):
            table[f"x_{goal}_{title}"] = np.nan_to_num(np.clip(logit(found[goal].to_numpy()) - table[f"base_{goal}"], -3, 3))
    parts = {period: table[frame.period_mask(table["race_date"], period)].reset_index(drop=True) for period in ("作る", "選ぶ")}
    sets = {"足さない": (), **{title: (title,) for title in names}, "全部": tuple(names)}
    head = ["足す券種", "重み", *[f"{period}の差 ÷ 標準誤差" for period in parts]]
    label = "確定オッズ・参考。実際には買えない" if mode == "final" else f"発走 {offset} 分前に見えていたオッズだけ"
    out = [f"# 連対率と3着以内率で、どの券種の票が情報を足すか（{label}）", "", "8 頭以上のレース。最後の評価の期間は含めていない。", ""]
    plans = []
    for goal, title_of_goal in (("top2", "2着以内"), ("top3", "3着以内")):
        rows, plain = [], {}
        for title, some in sets.items():
            columns = [f"base_{goal}", *[f"x_{goal}_{name}" for name in some]]
            weights = fit_logistic(parts["作る"][columns].to_numpy(float), parts["作る"][f"y_{goal}"].to_numpy(float))
            row = [title, "・".join(f"{name} {weight:+.2f}" for name, weight in zip(("出発点", *some), weights[1:]))]
            for period, part in parts.items():
                p, y = predict(part[columns].to_numpy(float), weights), part[f"y_{goal}"].to_numpy(float)
                score = pd.Series(np.where(y == 1, np.log(p), np.log(1 - p))).groupby(part["race_id"].to_numpy()).sum()
                plain.setdefault(period, score)
                gap = score - plain[period]
                row.append("－" if not some else f"{gap.mean() / gap.std(ddof=1) * len(gap) ** 0.5:+.1f}")
                part["ev"] = p * part["place_odds"]
            rows.append(row)
            if goal == "top3":
                plans += place_rows(title, parts)
        out += [f"## {title_of_goal}", "", common.table(head, rows), ""]
    out += ["## 複勝1点（期待値がいちばん高い馬）", "", common.table(["足す券種", "購入率の線", "期待値の線", *[f"{period}の{what}" for period in parts for what in ("購入率", "的中率", "回収率", "上位5件を除く")]], plans), ""]
    (common.REPORTS / f"55-連対率と3着以内率の比べ-{'確定' if mode == 'final' else f'K{offset}'}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def place_rows(title: str, parts: dict[str, pd.DataFrame]) -> list[list[str]]:
    rows, best = [], {period: part[part["ev"].notna()].loc[lambda some: some.groupby("race_id")["ev"].idxmax()] for period, part in parts.items()}
    for rate in RATES:
        line, cells = float(best["作る"]["ev"].nlargest(int(round(parts["作る"]["race_id"].nunique() * rate))).min()), []
        for period, some in best.items():
            paid = np.sort(some.loc[some["ev"] >= line, "place_payout"].fillna(0).to_numpy(float) / 100.0)
            cells += [common.pct(len(paid) / parts[period]["race_id"].nunique()), common.pct((paid > 0).mean()), common.pct(paid.mean()), common.pct(paid[:-5].sum() / len(paid))]
        rows.append([title, f"{rate:.0%}", f"{line:.2f}", *cells])
    return rows


if __name__ == "__main__":
    main()
