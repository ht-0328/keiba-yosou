"""買う時刻の予想から、全券種の買い目の候補（組ごとの的中の確率・払戻の見込み・期待値）を作る。

    uv run python "research/地方の予想の作り直し/analysis/a12_candidates.py" 12 full 作る＋選ぶ     # 断面・予想の組・期間

- 組の確率: 勝つ確率から、着順の依存関係（combo.py の λ2・λ3）を入れて作る。λ は作る期間の実際の 2・3 着で決める。
- 払戻の見込み: 組の発走前のオッズは過去分が無いので、「締め切りのときの市場の見立て」（そのときの単勝オッズ × 予想したオッズの動き）から同じ作り方で
  市場の側の組の確率 Q を作り、的中した組の実際の払戻を log(払戻) = α + β·log Q + γ·(log Q)² で当てる式を、券種ごとに作る期間で決める。
- 期待値 = 的中の確率 × 払戻の見込み ÷ 100。
- 決めた数（λ・式の係数）は data/combo-params-K<K>-<組>.json に残し、ほかの期間にはそのまま当てはめる（選ぶ期間・最後の期間の答えでは決めない）。
出力は data/cands-K<K>-<組>-<期間>.parquet。レース×券種ごとに、期待値の上位 KEEP 組と確率の上位 KEEP 組だけ残す（単勝・複勝は全部）。
"""

from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import combo  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

KEEP = 20
TICKETS = ("単勝", "複勝", "枠連", "馬連", "ワイド", "馬単", "3連複", "3連単")
LAMBDAS = np.round(np.arange(0.50, 1.151, 0.05), 2)


def race_arrays(table: pd.DataFrame, kind: str) -> list[dict]:
    """レースごとの配列（馬番・勝つ確率・締め切りのときの市場の見立て・枠・着順）。"""
    table = table.sort_values(["race_id", "horse_no"])
    table["pw"] = frame.normalize_in_race(table, f"won_{kind}")
    final = 1.0 / (table["win"] * np.exp(table[f"drift_{kind}"].clip(-1.5, 1.5)))
    table["q"] = (final / final.groupby(table["race_id"]).transform("sum")).to_numpy()
    races = []
    for race_id, part in table.groupby("race_id", sort=False):
        if len(part) < 2 or part["pw"].isna().any() or part["q"].isna().any():
            continue
        races.append({"race_id": race_id, "date": part["race_date"].iloc[0], "no": part["horse_no"].to_numpy(), "pw": part["pw"].to_numpy(), "q": part["q"].to_numpy(),
                      "frame": part["frame_no"].fillna(0).astype(int).to_numpy(), "finish": part["finish"].where(part["ran"]).to_numpy(),
                      "odds": part["win"].to_numpy(), "plo": part["plo"].to_numpy()})
    return races


def podium(race: dict) -> tuple[int, int, int] | None:
    """1〜3 着の添字（同着のないレースだけ）。"""
    finish = race["finish"]
    spots = [np.flatnonzero(finish == rank) for rank in (1, 2, 3)]
    if any(len(spot) != 1 for spot in spots):
        return None
    return int(spots[0][0]), int(spots[1][0]), int(spots[2][0])


def fit_lambdas(races: list[dict], name: str) -> tuple[float, float]:
    """2 着・3 着の割り振りの λ（実際の 2・3 着に付けた条件付き確率の対数の合計がいちばん大きい値）。"""
    totals2, totals3 = np.zeros(len(LAMBDAS)), np.zeros(len(LAMBDAS))
    for race in races:
        spots = podium(race)
        if spots is None:
            continue
        for at, value in enumerate(LAMBDAS):
            second, third = combo.order_log_likelihood(race[name], *spots, float(value), float(value))
            totals2[at] += second
            totals3[at] += third
    return float(LAMBDAS[int(np.argmax(totals2))]), float(LAMBDAS[int(np.argmax(totals3))])


def tables(p: np.ndarray, frames: np.ndarray, lambda2: float, lambda3: float) -> dict[str, np.ndarray]:
    """券種ごとの「組の確率の表」。添字は馬（枠連だけ枠 1〜8）。"""
    return tables_from(p, *combo.order_probabilities(p, lambda2, lambda3), frames)


def tables_from(p: np.ndarray, exacta: np.ndarray, trifecta: np.ndarray, frames: np.ndarray) -> dict[str, np.ndarray]:
    """馬単の表と3連単の表から、ほかの券種の表を作る。"""
    n = len(p)
    quinella = combo.quinella(exacta)
    trio = combo.trio(trifecta)
    out = {"単勝": p, "馬単": exacta, "馬連": quinella, "3連単": trifecta, "3連複": trio, "ワイド": combo.wide(trio) / 1.0}
    out["複勝"] = combo.place(trifecta) if n >= 8 else combo.top2(exacta)
    bracket = np.zeros((9, 9))
    for i in range(n):
        for j in range(i + 1, n):
            low, high = sorted((frames[i], frames[j]))
            bracket[low, high] += quinella[i, j]
    out["枠連"] = bracket
    return out


def combos_of(ticket: str, n: int, frames: np.ndarray) -> np.ndarray:
    """券種の全部の組（添字の配列。列は a・b・c。使わない欄は -1）。"""
    if ticket in ("単勝", "複勝"):
        return np.array([[i, -1, -1] for i in range(n)])
    if ticket in ("馬連", "ワイド"):
        return np.array([[i, j, -1] for i, j in combinations(range(n), 2)])
    if ticket == "馬単":
        return np.array([[i, j, -1] for i in range(n) for j in range(n) if i != j])
    if ticket == "3連複":
        return np.array([[i, j, k] for i, j, k in combinations(range(n), 3)]) if n >= 3 else np.zeros((0, 3), dtype=int)
    if ticket == "3連単":
        return np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n) if len({i, j, k}) == 3]) if n >= 3 else np.zeros((0, 3), dtype=int)
    counts = np.bincount(frames, minlength=9)
    pairs = [[a, b, -1] for a in range(1, 9) for b in range(a, 9) if counts[a] and counts[b] and (a != b or counts[a] >= 2)]
    return np.array(pairs) if pairs else np.zeros((0, 3), dtype=int)


def lookup(table: np.ndarray, combos: np.ndarray) -> np.ndarray:
    if table.ndim == 1:
        return table[combos[:, 0]]
    if table.ndim == 2:
        return table[combos[:, 0], combos[:, 1]]
    return table[combos[:, 0], combos[:, 1], combos[:, 2]]


def numbers(ticket: str, race: dict, combos: np.ndarray) -> np.ndarray:
    """添字を馬番（枠連は枠番）に直す。使わない欄は 0。"""
    if ticket == "枠連":
        return np.where(combos >= 0, combos, 0)
    return np.where(combos >= 0, race["no"][np.clip(combos, 0, None)], 0)


def winners(payouts: pd.DataFrame) -> dict[tuple[str, str], list[tuple[int, int, int, float]]]:
    out: dict[tuple[str, str], list[tuple[int, int, int, float]]] = {}
    for race_id, ticket, a, b, c, payout in payouts[["race_id", "ticket", "a", "b", "c", "payout"]].itertuples(index=False):
        out.setdefault((str(race_id), ticket), []).append((int(a), int(b), int(c), float(payout)))
    return out


def fit_payout(races: list[dict], won: dict, lambdas: tuple[float, float]) -> dict[str, list[float]]:
    """券種ごとに、的中した組の log(払戻 ÷ 100) を、市場の側の組の確率 Q の対数の2次式で当てる。最後の数は、対数を戻すときの掛け目。"""
    samples: dict[str, list[tuple[float, float]]] = {ticket: [] for ticket in TICKETS}
    for race in races:
        market = tables(race["q"], race["frame"], *lambdas)
        index = {int(no): at for at, no in enumerate(race["no"])}
        for ticket in TICKETS:
            if len(race["no"]) < 5 and ticket == "複勝":
                continue
            for a, b, c, payout in won.get((race["race_id"], ticket), []):
                if ticket == "枠連":
                    q = market[ticket][min(a, b), max(a, b)]
                else:
                    try:
                        spots = [index[no] for no in (a, b, c) if no > 0]
                    except KeyError:
                        continue
                    q = market[ticket][tuple(spots)] if len(spots) > 1 else market[ticket][spots[0]]
                if q > 0 and payout > 0:
                    samples[ticket].append((np.log(q), np.log(payout / 100.0)))
    params = {}
    for ticket, rows in samples.items():
        x, y = np.array(rows).T
        design = np.column_stack([np.ones_like(x), x, x * x])
        coefficient, *_ = np.linalg.lstsq(design, y, rcond=None)
        ratio = np.exp(y) / np.exp(design @ coefficient)
        smear = float(np.clip(ratio, None, np.quantile(ratio, 0.995)).mean())
        params[ticket] = [float(value) for value in coefficient] + [smear, float(len(rows))]
    return params


def payout_hat(q: np.ndarray, params: list[float]) -> np.ndarray:
    x = np.log(np.clip(q, 1e-9, 1))
    return 100.0 * np.exp(params[0] + params[1] * x + params[2] * x * x) * params[3]


def candidates(races: list[dict], lambdas: dict[str, list[float]], payout_params: dict[str, list[float]]) -> pd.DataFrame:
    parts = []
    for race in races:
        n = len(race["no"])
        model = tables(race["pw"], race["frame"], *lambdas["model"])
        market = tables(race["q"], race["frame"], *lambdas["market"])
        for ticket in TICKETS:
            if ticket == "複勝" and n < 5:
                continue
            combos = combos_of(ticket, n, race["frame"])
            if len(combos) == 0:
                continue
            p, q = lookup(model[ticket], combos), lookup(market[ticket], combos)
            pay = np.maximum(payout_hat(q, payout_params[ticket]), 100.0)
            ev = p * pay / 100.0
            rank_ev = np.empty(len(ev), dtype=int)
            rank_ev[np.argsort(-ev, kind="stable")] = np.arange(1, len(ev) + 1)
            rank_p = np.empty(len(p), dtype=int)
            rank_p[np.argsort(-p, kind="stable")] = np.arange(1, len(p) + 1)
            keep = np.ones(len(ev), dtype=bool) if ticket in ("単勝", "複勝") else (rank_ev <= KEEP) | (rank_p <= KEEP)
            nos = numbers(ticket, race, combos[keep])
            parts.append(pd.DataFrame({"race_id": race["race_id"], "ticket": ticket, "a": nos[:, 0], "b": nos[:, 1], "c": nos[:, 2], "p": p[keep], "q": q[keep],
                                       "pay_hat": pay[keep], "ev": ev[keep], "rank_ev": rank_ev[keep], "rank_p": rank_p[keep], "combos": len(ev)}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    common.lower_priority()
    offset, kind, period = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    path = common.DATA / f"combo-params-K{offset}-{kind}.json"
    started = time.perf_counter()
    if not path.exists():
        build = race_arrays(frame.deck(offset, "作る"), kind)
        lambdas = {"model": list(fit_lambdas(build, "pw")), "market": list(fit_lambdas(build, "q"))}
        params = fit_payout(build, winners(frame.payouts()), tuple(lambdas["market"]))
        path.write_text(json.dumps({"lambdas": lambdas, "payout": params}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"決めた数（作る期間・{len(build):,} レース・{time.perf_counter() - started:.0f} 秒）: {lambdas} {params}", flush=True)
    saved = json.loads(path.read_text(encoding="utf-8"))
    races = race_arrays(frame.deck(offset, period), kind)
    table = candidates(races, saved["lambdas"], saved["payout"])
    table.to_parquet(common.DATA / f"cands-K{offset}-{kind}-{period}.parquet", index=False)
    print(f"{period}: {len(races):,} レース・候補 {len(table):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
