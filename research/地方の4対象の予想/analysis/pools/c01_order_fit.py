"""着順の確率の指数（1着・2着・3着）を対象ごとに決め、9券種の当たる確率が実際と合うかを確かめる。

    uv run python "research/地方の4対象の予想/analysis/pools/c01_order_fit.py"

- 1着の指数: 市場の割合（1 ÷ 確定の単勝）の何乗が勝つ確率に合うか。2着・3着の指数: 残りの馬の「勝つ確率の何乗」の割合で決まるか。
- 決めるのは 2016 年〜「作る」の終わり。レースの少ない高知ファイナルと交流重賞は、平地の全体（南関東）の値を出発点に、離れすぎないように少し引き戻す（標準偏差 PRIOR の事前分布）。
- 確かめ（選ぶ期間）: 確率の帯ごとの、当たった割合と確率の平均。確定オッズの市場から作った勝つ確率で行う（部品の確かめ。買う時刻の確かめは c03）。
同着のレースは指数の学習から外し、確かめでは払戻のあった組を全部当たりに数える。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import pool_order  # noqa: E402
import tickets  # noqa: E402

PRIOR = 0.05
BANDS = [0, 0.001, 0.003, 0.01, 0.03, 0.06, 0.1, 0.2, 0.4, 1.0001]


def races_of(entries: pd.DataFrame) -> list[tuple]:
    """レースごとの（race_id・市場の割合・着順・馬番・枠番）。"""
    entries = entries[(entries["final_win"] > 0) & (entries["finish"] > 0)].sort_values(["race_id", "horse_no"])
    out = []
    for race_id, part in entries.groupby("race_id", sort=False):
        inverse = 1.0 / part["final_win"].to_numpy(float)
        out.append((race_id, inverse / inverse.sum(), part["finish"].to_numpy(int), part["horse_no"].to_numpy(int), part["frame"].to_numpy(int)))
    return out


def stage_rows(races: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """馬番の位置に log(割合) を置いた 18 頭の表と、1〜3着の馬の位置（ちょうど1頭ずつのレースだけ）。"""
    logs, places = [], []
    for _, share, finish, numbers, _ in races:
        at = [np.flatnonzero(finish == place) for place in (1, 2, 3)]
        if all(len(one) == 1 for one in at) and len(share) >= 5 and numbers.max() <= 18:
            row = np.full(18, -np.inf)
            row[numbers - 1] = np.log(share)
            logs.append(row)
            places.append([numbers[one[0]] - 1 for one in at])
    return np.array(logs), np.array(places)


def stage_design(logs: np.ndarray, places: np.ndarray, stage: int, lanes: bool) -> tuple[np.ndarray, np.ndarray]:
    """その段（0 = 1着）の材料（レース × 18 × 材料）と、まだ残っている馬の印。材料は log(割合)・先に来た馬との馬番の差が 1・2・3 か。"""
    row, alive = np.arange(len(logs)), np.isfinite(logs)
    columns = [np.where(alive, logs, 0.0)]
    alive = alive.copy()
    for before in range(stage):
        alive[row, places[:, before]] = False
    if lanes and stage:
        gaps = np.abs(np.arange(18)[None, None, :] - places[:, :stage, None])
        columns += [(gaps == distance).sum(axis=1).astype(float) for distance in (1, 2, 3)]
    return np.stack(columns, axis=2), alive


def fit_stage(logs: np.ndarray, places: np.ndarray, stage: int, lanes: bool, center: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """条件付きロジットをニュートン法で解く。返すのは係数と標準誤差。"""
    x, alive = stage_design(logs, places, stage, lanes)
    beta = np.zeros(x.shape[2])
    beta[0] = 1.0 if center is None else center
    middle, ridge = beta.copy(), np.zeros(x.shape[2])
    if center is not None:
        ridge[0] = 1.0 / PRIOR ** 2
    actual = x[np.arange(len(x)), places[:, stage]].sum(axis=0)
    for _ in range(15):
        score = np.where(alive, x @ beta, -np.inf)
        p = np.exp(score - score.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        mean = np.einsum("rh,rhk->rk", p, x)
        bend = np.einsum("rh,rhk,rhl->kl", p, x, x, optimize=True) - mean.T @ mean + np.diag(ridge)
        step = np.linalg.solve(bend, actual - mean.sum(axis=0) - ridge * (beta - middle))
        beta = beta + step
        if np.abs(step).max() < 1e-7:
            break
    return beta, np.sqrt(np.diag(np.linalg.inv(bend)))


def hits_of(payouts: pd.DataFrame) -> set[tuple]:
    return set(payouts[payouts["a"] > 0][["race_id", "ticket", "a", "b", "c"]].itertuples(index=False, name=None))


def calibration(target: str, races: list[tuple], power: dict[str, float], hits: set[tuple], sold: dict[str, set[str]], plain: bool = False) -> pd.DataFrame:
    """券種と確率の帯ごとの、組の数・確率の平均・当たった割合。"""
    parts = []
    for race_id, share, _, numbers, frames in races:
        win = share ** (1.0 if plain else power["first"])
        use = {**power, "second": 1.0, "third": 1.0, "near_second": [0.0] * 3, "near_third": [0.0] * 3} if plain else power
        table = tickets.probabilities(pool_order.order(win / win.sum(), numbers, "", use), numbers, frames, sold.get(race_id, ()))
        if table.empty:
            continue
        key = table["ticket"].to_numpy()
        hit = np.fromiter(((race_id, *row) in hits for row in zip(key, table["a"].to_numpy(), table["b"].to_numpy(), table["c"].to_numpy())), dtype=float, count=len(table))
        parts.append(pd.DataFrame({"ticket": key, "band": np.digitize(table["p"], BANDS), "p": table["p"].to_numpy(), "hit": hit,
                                   "kind": np.where((key == "枠連") | (key == "枠単"), np.where(table["a"] == table["b"], "ゾロ目", "ふつう"), np.where((key == "複勝") & (len(numbers) <= 7), "7頭以下", "ふつう"))}))
        if len(parts) >= 200:
            parts = [pd.concat(parts).groupby(["ticket", "kind", "band"], as_index=False).agg(n=("p", "size"), p=("p", "sum"), hit=("hit", "sum"))] if "n" not in parts[0] else \
                [pd.concat([parts[0], pd.concat(parts[1:]).groupby(["ticket", "kind", "band"], as_index=False).agg(n=("p", "size"), p=("p", "sum"), hit=("hit", "sum"))]).groupby(["ticket", "kind", "band"], as_index=False).sum()]
    first, rest = (parts[0], parts[1:]) if "n" in parts[0] else (None, parts)
    last = pd.concat(rest).groupby(["ticket", "kind", "band"], as_index=False).agg(n=("p", "size"), p=("p", "sum"), hit=("hit", "sum")) if rest else None
    return pd.concat([one for one in (first, last) if one is not None]).groupby(["ticket", "kind", "band"], as_index=False).sum().assign(target=target)


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "finish", "final_win"])
    entries = entries.merge(table[table["date"] < base.FINAL_FROM], on="race_id")
    past = {target: stage_rows(races_of(entries[(entries["target"] == target) & (entries["date"] < base.PERIODS[target]["選ぶ"][0])])) for target in base.TARGETS}
    flat = [fit_stage(*past[base.SOUTH], stage, True)[0] for stage in range(3)]
    result, rows = {}, []
    for target in base.TARGETS:
        logs, places = past[target]
        few = target in base.ALWAYS
        alone = [fit_stage(logs, places, stage, True) for stage in range(3)]
        chosen = [fit_stage(logs, places, stage, False, flat[stage][0])[0] if few else alone[stage][0] for stage in range(3)]
        # 部品に渡すのは「勝つ確率」なので、2着・3着の指数は 1着の指数で割った値にする。レースの少ない2対象の、馬番の近さの上乗せは南関東の値を借りる
        result[target] = {"first": chosen[0][0], "second": chosen[1][0] / chosen[0][0], "third": chosen[2][0] / chosen[0][0],
                          "near_second": (flat[1] if few else chosen[1])[1:].tolist(), "near_third": (flat[2] if few else chosen[2])[1:].tolist()}
        rows.append([target, f"{len(logs):,}", *[f"{alone[at][0][0]:.3f}±{alone[at][1][0]:.3f}" for at in range(3)],
                     *["・".join(f"{value:+.3f}±{error:.3f}" for value, error in zip(alone[at][0][1:], alone[at][1][1:])) for at in (1, 2)], *[f"{result[target][name]:.3f}" for name in ("first", "second", "third")]])
    pool_order.PATH.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    text = [common.table(["対象", "学んだレース", "1着の指数（市場の割合）", "2着", "3着", "2着: 馬番の差 1・2・3 の上乗せ（log）", "3着: 同", "使う値: 勝つ確率へ", "使う値: 2着（勝つ確率の何乗）", "使う値: 3着"], rows), ""]
    print(text[0], flush=True)
    (pool_paths.REPORT / "着順の指数.md").write_text("\n".join(text), encoding="utf-8")
    payouts, sold = pd.read_parquet(base.DATA / "payouts.parquet"), pd.read_parquet(base.DATA / "sold.parquet")
    sold = sold[sold["sold"] == 1]
    checks = []
    for target in base.TARGETS:
        first, end = base.PERIODS[target]["選ぶ"]
        part = entries[(entries["target"] == target) & (entries["date"] >= first) & (entries["date"] < end)]
        ids = set(part["race_id"])
        races = races_of(part)
        if len(races) > 1500:
            races = races[::2]
        hits, on_sale = hits_of(payouts[payouts["race_id"].isin(ids)]), sold[sold["race_id"].isin(ids)].groupby("race_id")["ticket"].agg(set).to_dict()
        for plain in (False, True):
            checks.append(calibration(target, races, result[target], hits, on_sale, plain).assign(form="指数なし" if plain else "指数あり"))
        print(target, len(races), flush=True)
    pd.concat(checks).to_parquet(pool_paths.DATA / "calibration-final.parquet", index=False)


if __name__ == "__main__":
    main()
