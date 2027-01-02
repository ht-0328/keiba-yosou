"""対戦の結果から馬の強さの点数を付け、出走馬どうしの比べ・過去の相手の強さ・直接の対戦の材料を作る。

点数は、レースの着順を「出走馬どうしの総当たり」と見て更新する（多頭数用の Elo）。その日のレースの材料には、前の日までの結果だけで作った点数を使う
（同じ日の結果は、その日が終わってからまとめて反映する）。学ぶ値は無く、決めた値は下の定数だけ（結果を見て変えない）。
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

#: 点数の出発点・勝ち負けの見込みの幅・更新の大きさ（走った数が少ないうちは大きく動かす）。
START, SCALE, K_EARLY, K_LATE, EARLY_RUNS = 1500.0, 400.0, 40.0, 24.0, 5
#: 過去の相手を振り返る走の数。
RECENT = 5
COLUMNS = ("強さ", "強さ_芝ダ別", "強さ_走数", "強さ_順位", "強さ_最良との差", "強さ_偏差", "強さ_次の馬との差", "強さ_芝ダ別_順位", "強さ_芝ダ別_最良との差",
           "相手の平均の強さ", "強さ_近3走の伸び", "強さ_最高との差", "過去の相手の強さ_当時", "過去の相手の強さ_いま", "過去の相手の伸び", "負かした相手の強さ_いま",
           "負けた相手の強さ_いま", "対戦_回数", "対戦_勝ち越し", "対戦_勝った割合")


def rating_materials(runs: pd.DataFrame) -> pd.DataFrame:
    """``runs`` は ``material_runs.prepared`` の形（発走時刻の順）。返す表は ``runs`` と同じ行の並びで、列は ``COLUMNS``。"""
    horse, count = pd.factorize(runs["horse_id"])[0], int(runs["horse_id"].nunique())
    surface = (runs["surface"] == "芝").to_numpy().astype(int)
    finish = runs["finish"].to_numpy(dtype=float, na_value=np.nan)
    state = _State(count)
    out = np.full((len(runs), len(COLUMNS)), np.nan)
    day_codes = pd.factorize(runs["date"])[0]
    race_codes = pd.factorize(runs["race_id"])[0]
    for day in range(int(day_codes.max()) + 1 if len(runs) else 0):
        rows = np.flatnonzero(day_codes == day)
        races = [rows[race_codes[rows] == code] for code in pd.unique(race_codes[rows])]
        for index in races:
            out[index] = state.entry_features(horse[index], surface[index[0]])
        for index in races:
            state.record(horse[index], finish[index], surface[index[0]])
        state.close_day()
    return pd.DataFrame(out, columns=list(COLUMNS), index=runs.index)


class _State:
    """馬ごとの点数と、近走の相手・直接の対戦の記録。``entry_features`` は読むだけ、``record`` はその日の結果をためる、``close_day`` でまとめて反映する。"""

    def __init__(self, count: int) -> None:
        self._rating = np.full(count, START)
        self._by_surface = np.full((count, 2), START)
        self._runs = np.zeros(count, dtype=int)
        self._history: list[deque[float]] = [deque(maxlen=3) for _ in range(count)]
        self._best = np.full(count, START)
        self._recent: list[deque[tuple[np.ndarray, np.ndarray, float]]] = [deque(maxlen=RECENT) for _ in range(count)]
        self._pairs: dict[int, list[int]] = {}
        self._count = count
        self._pending: list[tuple[np.ndarray, np.ndarray, int]] = []

    def entry_features(self, horses: np.ndarray, surface: int) -> np.ndarray:
        rating, own = self._rating[horses], self._by_surface[horses, surface]
        size = len(horses)
        table = np.full((size, len(COLUMNS)), np.nan)
        table[:, 0], table[:, 1], table[:, 2] = rating, own, self._runs[horses]
        table[:, 3], table[:, 4], table[:, 5], table[:, 6] = _rank(rating), rating - rating.max(), _zscore(rating), _gap_to_next(rating)
        table[:, 7], table[:, 8] = _rank(own), own - own.max()
        table[:, 9] = (rating.sum() - rating) / (size - 1) if size > 1 else np.nan
        for position, horse in enumerate(horses):
            history = self._history[horse]
            table[position, 10] = rating[position] - history[0] if len(history) == 3 else np.nan
            table[position, 11] = rating[position] - self._best[horse]
            table[position, 12:17] = self._opponents(horse)
            table[position, 17:20] = self._meetings(horse, horses)
        return table

    def record(self, horses: np.ndarray, finish: np.ndarray, surface: int) -> None:
        self._pending.append((horses, finish, surface))

    def close_day(self) -> None:
        for horses, finish, surface in self._pending:
            known = np.isfinite(finish)
            if known.sum() < 2:
                continue
            self._update(horses[known], finish[known], surface)
        self._pending = []

    def _update(self, horses: np.ndarray, finish: np.ndarray, surface: int) -> None:
        before = self._rating[horses].copy()
        field_mean = (before.sum() - before) / (len(horses) - 1)
        for position, horse in enumerate(horses):
            self._recent[horse].append((np.delete(horses, position), np.sign(np.delete(finish, position) - finish[position]), float(field_mean[position])))
            self._history[horse].append(float(before[position]))
        self._rating[horses] = before + _elo_change(before, finish, self._runs[horses])
        by_surface = self._by_surface[horses, surface]
        self._by_surface[horses, surface] = by_surface + _elo_change(by_surface, finish, self._runs[horses])
        self._runs[horses] += 1
        self._best[horses] = np.maximum(self._best[horses], self._rating[horses])
        for first in range(len(horses)):
            for second in range(first + 1, len(horses)):
                low, high = (first, second) if horses[first] < horses[second] else (second, first)
                record = self._pairs.setdefault(int(horses[low]) * self._count + int(horses[high]), [0, 0])
                record[0] += 1
                record[1] += int(finish[low] < finish[high])

    def _opponents(self, horse: int) -> np.ndarray:
        """近走の相手の強さ: 当時の平均・いまの平均・その差・負かした相手のいまの平均・負けた相手のいまの平均。"""
        recent = self._recent[horse]
        if not recent:
            return np.full(5, np.nan)
        then = float(np.mean([item[2] for item in recent]))
        others = np.concatenate([item[0] for item in recent])
        signs = np.concatenate([item[1] for item in recent])
        now = self._rating[others]
        beaten, lost = now[signs > 0], now[signs < 0]
        return np.array([then, now.mean(), now.mean() - then, beaten.mean() if len(beaten) else np.nan, lost.mean() if len(lost) else np.nan])

    def _meetings(self, horse: int, field: np.ndarray) -> np.ndarray:
        """今日の相手との過去の対戦: 回数・勝ち越し（勝ち − 負け）・勝った割合。"""
        count = wins = 0
        for other in field:
            if other == horse:
                continue
            low, high = (horse, other) if horse < other else (other, horse)
            record = self._pairs.get(int(low) * self._count + int(high))
            if record is None:
                continue
            count += record[0]
            wins += record[1] if low == horse else record[0] - record[1]
        return np.array([count, 2 * wins - count, wins / count if count else np.nan])


def _elo_change(rating: np.ndarray, finish: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """1レースの結果での点数の動き。総当たりの勝ち負け（同着は半分）と、点数の差から見た見込みの差に、更新の大きさを掛ける。"""
    gap = rating[None, :] - rating[:, None]
    expected = 1.0 / (1.0 + 10.0 ** (gap / SCALE))
    actual = (finish[:, None] < finish[None, :]).astype(float) + 0.5 * (finish[:, None] == finish[None, :])
    np.fill_diagonal(expected, 0.0)
    np.fill_diagonal(actual, 0.0)
    step = np.where(runs < EARLY_RUNS, K_EARLY, K_LATE)
    return step * (actual.sum(axis=1) - expected.sum(axis=1)) / (len(rating) - 1) * np.sqrt(len(rating) - 1)


def _rank(values: np.ndarray) -> np.ndarray:
    """高い順の順位（1 がいちばん高い）。"""
    return (-values).argsort().argsort() + 1.0


def _zscore(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else np.zeros(len(values))


def _gap_to_next(values: np.ndarray) -> np.ndarray:
    """自分のすぐ下の馬との差（いちばん低い馬は、すぐ上の馬との差の符号を変えた値）。"""
    order = np.argsort(-values)
    ordered = values[order]
    gaps = np.empty(len(values))
    if len(values) == 1:
        return np.zeros(1)
    gaps[order[:-1]] = ordered[:-1] - ordered[1:]
    gaps[order[-1]] = ordered[-1] - ordered[-2]
    return gaps
