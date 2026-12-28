"""型を入れた着順の確率: 単勝の売れ方から出した確率に、中央か地方か・その中の人気の順・距離・競馬場の足し算を入れる。

1着・2着・3着の3つの段を別々に学ぶ。段の点数 = 指数 × log(勝つ見込み) ＋ 足し算。足し算は 0 へ引き戻す（標準偏差 PRIOR の事前の見込み）。
学ぶのは、中央の馬が出た地方の平地のレース（交流重賞と、条件交流・準重賞・特別）の、確定の単勝と着順だけ。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

VENUES = ("30", "35", "42", "43", "44", "45", "46", "47", "48", "50", "51", "54", "55")
NAMES = ("中央の2・3番手", "中央の4番手以下", "地方の5番人気以内", "地方の6番人気以下", "地方×1801〜2000m", "地方×2001m以上", *[f"地方×{code}" for code in VENUES])
PRIOR = 0.3


@dataclass(frozen=True)
class Typed:
    """3つの段の指数（1着は 1）と足し算の係数。"""

    powers: tuple[float, float, float]
    betas: tuple[np.ndarray, np.ndarray, np.ndarray]

    @classmethod
    def read(cls, saved: dict[str, list]) -> "Typed":
        """``saved()`` で書いたものを読み戻す。足し算は名前で引くので、材料の並びが変わっても取り違えない。"""
        return cls(tuple(saved["powers"]), tuple(np.array([beta[name] for name in NAMES]) for beta in saved["betas"]))

    def saved(self) -> dict[str, list]:
        """JSON に書く形。"""
        return {"powers": list(self.powers), "betas": [dict(zip(NAMES, map(float, beta))) for beta in self.betas]}

    def weights(self, horses: pd.DataFrame) -> list[np.ndarray]:
        """段ごとの、馬の重み（m の指数乗 × exp(足し算)）。"""
        log_m, x = np.log(horses["m"].to_numpy(float)), design(horses)
        return [np.exp(power * log_m + x @ beta) for power, beta in zip(self.powers, self.betas)]

    def order(self, horses: pd.DataFrame) -> np.ndarray:
        """1レースの 3 連単の確率の表 order[i, j, k]（馬の並びは ``horses`` の行の順。合計 1）。"""
        first, second, third = self.weights(horses)
        count = len(first)
        left2 = second.sum() - second                                                      # 1着の馬を除いた2着の重みの合計
        left3 = third.sum() - third[:, None] - third[None, :]                              # 1着と2着の馬を除いた3着の重みの合計
        with np.errstate(divide="ignore", invalid="ignore"):
            table = (first / first.sum())[:, None, None] * (second[None, :, None] / left2[:, None, None]) * (third[None, None, :] / left3[:, :, None])
        index = np.arange(count)
        same = (index[:, None, None] == index[None, :, None]) | (index[:, None, None] == index[None, None, :]) | (index[None, :, None] == index[None, None, :])
        return np.where(same, 0.0, table)


def design(horses: pd.DataFrame) -> np.ndarray:
    """足し算の材料（NAMES の順）。基準は中央の1番手。``horses`` は is_jra・side_rank（中央の中・地方の中の人気の順）・pop・distance・venue。"""
    jra, side, pop = horses["is_jra"].to_numpy(bool), horses["side_rank"].to_numpy(), horses["pop"].to_numpy()
    distance, venue = horses["distance"].to_numpy(), horses["venue"].astype(str).to_numpy()
    local = ~jra
    columns = [jra & np.isin(side, (2, 3)), jra & (side >= 4), local & (pop <= 5), local & (pop >= 6), local & (distance > 1800) & (distance <= 2000), local & (distance > 2000), *[local & (venue == code) for code in VENUES]]
    return np.column_stack(columns).astype(float)


def fit_stage(log_m: np.ndarray, x: np.ndarray, codes: np.ndarray, won: np.ndarray, power: float) -> np.ndarray:
    """1つの段の足し算。``codes`` はレースの番号（0 から）、``won`` はその段で選ばれた馬。"""
    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        score = power * log_m + x @ beta
        top = np.full(codes.max() + 1, -np.inf)
        np.maximum.at(top, codes, score)
        value = np.exp(score - top[codes])
        total = np.bincount(codes, value)
        p = value / total[codes]
        return float(-(score[won] - top[codes[won]] - np.log(total[codes[won]])).sum() + (beta ** 2).sum() / (2 * PRIOR ** 2)), x.T @ (p - won) + beta / PRIOR ** 2

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x


def fit(past: pd.DataFrame, powers: tuple[float, float]) -> Typed:
    """``past``（race_id・m・finish と design の列）で3つの段を学ぶ。前の着順の馬を除いた残りから選ぶ形にする。同着・欠けのあるレースは、その段だけ使わない。"""
    whole = (1.0, *powers)
    betas = []
    for stage, power in enumerate(whole, 1):
        rows = past[~past["finish"].between(1, stage - 1)] if stage > 1 else past
        good = past.groupby("race_id")["finish"].agg(lambda finish: all((finish == place).sum() == 1 for place in range(1, stage + 1)))
        rows = rows[rows["race_id"].isin(good.index[good])]
        betas.append(fit_stage(np.log(rows["m"].to_numpy(float)), design(rows), pd.factorize(rows["race_id"])[0], (rows["finish"] == stage).to_numpy(), power))
    return Typed(whole, tuple(betas))
