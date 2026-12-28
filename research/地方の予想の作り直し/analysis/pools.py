"""券種ごとのオッズから、馬ごとの「勝つ確率」を読む部品。

券種によって当てるものが違う（馬連 = 2着以内の2頭、ワイド = 3着以内の2頭、枠連 = 2着以内の2つの枠 など）ので、そのまま並べても比べられない。
どの券種も「馬ごとの強さ」から着順がハーヴィルの式で決まると見て、その券種のオッズにいちばん合う強さを探す。強さはレースの中の合計が 1 で、そのまま勝つ確率になる。

- 券種のオッズから読む割合: 1÷オッズ を、レースの中で合計 1 にしたもの（ワイド・3連複・複勝も、合計を 1 にして形だけを比べる）。
- 探し方: 強さから出した組の確率を合計 1 にそろえ、オッズの割合との食い違い（交差エントロピー）が小さくなるまで、強さを掛け算で直す。
  1回ごとに「その馬が入る組の、オッズの割合の合計 ÷ 式の割合の合計」を（組に入る頭数で割った指数で）掛ける。合計が 1 のまま、少しずつ近づく。
- 馬単・3連単は、1着の馬ごとに割合を足すだけで勝つ確率になる（``first_share``）。
"""

from __future__ import annotations

import numpy as np

ROUNDS = 40
FLOOR = 1e-6


def shares(odds: np.ndarray) -> np.ndarray:
    """オッズ（最初の軸がレース。発売の無い所は NaN）を、レースの中の合計が 1 の割合にする。"""
    inverse = np.where(np.isfinite(odds) & (odds > 0), 1.0 / np.where(odds > 0, odds, 1.0), 0.0)
    total = inverse.reshape(len(odds), -1).sum(axis=1).reshape((-1,) + (1,) * (odds.ndim - 1))
    return np.divide(inverse, total, out=np.zeros_like(inverse), where=total > 0)


def exacta(strength: np.ndarray) -> np.ndarray:
    """強さ（レース × 馬）→ 1着・2着の組の確率（レース × 馬 × 馬）。"""
    rest = np.clip(1.0 - strength, 1e-9, None)
    out = strength[:, :, None] * strength[:, None, :] / rest[:, :, None]
    index = np.arange(strength.shape[1])
    out[:, index, index] = 0.0
    return out


def trifecta(strength: np.ndarray) -> np.ndarray:
    """強さ → 1着・2着・3着の組の確率（レース × 馬 × 馬 × 馬）。"""
    first_two = exacta(strength)
    rest = np.clip(1.0 - strength[:, :, None] - strength[:, None, :], 1e-9, None)
    out = (first_two / rest)[:, :, :, None] * strength[:, None, None, :]
    index = np.arange(strength.shape[1])
    out[:, index, :, index] = 0.0
    out[:, :, index, index] = 0.0
    return out


def upper(pair: np.ndarray) -> np.ndarray:
    """順番のある組の確率を、順番を問わない組（上三角）にまとめる。"""
    both = pair + np.swapaxes(pair, 1, 2)
    return np.triu(both, 1)


def quinella(strength: np.ndarray) -> np.ndarray:
    return upper(exacta(strength))


def wide(strength: np.ndarray) -> np.ndarray:
    """2頭とも3着以内に来る確率（上三角）。"""
    three = trifecta(strength)
    return upper(three.sum(axis=3) + three.sum(axis=2) + three.sum(axis=1))


def place(strength: np.ndarray, paid: np.ndarray) -> np.ndarray:
    """複勝の対象（``paid`` = 3 か 2 着まで）に入る確率（レース × 馬）。"""
    two = exacta(strength)
    second = two.sum(axis=1)
    third = trifecta(strength).sum(axis=(1, 2))
    return strength + second + np.where(paid[:, None] >= 3, third, 0.0)


def bracket_pairs(strength: np.ndarray, frames: np.ndarray, size: int = 8) -> np.ndarray:
    """枠連の組の確率（上三角と、同じ枠どうしの対角）。``frames`` は馬ごとの枠番（1〜8。いない馬は 0）。"""
    two = exacta(strength)
    member = (frames[:, :, None] == np.arange(1, size + 1)[None, None, :]).astype(float)
    pair = np.einsum("rij,ria,rjb->rab", two, member, member)
    out = np.triu(pair + np.swapaxes(pair, 1, 2), 1)
    index = np.arange(size)
    out[:, index, index] = pair[:, index, index]
    return out


def first_share(odds: np.ndarray) -> np.ndarray:
    """馬単・3連単のオッズ → 1着の馬ごとの割合の合計（勝つ確率）。"""
    return shares(odds).reshape(len(odds), odds.shape[1], -1).sum(axis=2)


def _update(strength: np.ndarray, target: np.ndarray, model: np.ndarray, power: float) -> np.ndarray:
    """馬ごとの割合の合計（オッズ側 target・式の側 model）が近づくように、強さを直して合計を 1 に戻す。"""
    out = strength * np.where(model > 0, (np.clip(target, FLOOR, None) / np.clip(model, FLOOR, None)) ** power, 0.0)
    return out / np.clip(out.sum(axis=1, keepdims=True), FLOOR, None)


def _pair_marginal(share: np.ndarray) -> np.ndarray:
    return share.sum(axis=2) + share.sum(axis=1)


def strength_from_pairs(odds: np.ndarray, start: np.ndarray, probability=quinella, power: float = 0.7, rounds: int = ROUNDS) -> np.ndarray:
    """馬連・ワイドのオッズ（レース × 馬 × 馬の上三角）に合う強さ。``start`` は始めの強さ（単勝の確率。いない馬は 0）。"""
    share = shares(odds)
    known = share > 0
    target = _pair_marginal(share)
    strength = np.where(target > 0, start, 0.0)
    strength = strength / np.clip(strength.sum(axis=1, keepdims=True), FLOOR, None)
    for _ in range(rounds):
        model = np.where(known, probability(strength), 0.0)
        model = model / np.clip(model.sum(axis=(1, 2), keepdims=True), FLOOR, None)
        strength = _update(strength, target, _pair_marginal(model), power)
    return strength


def strength_from_brackets(odds: np.ndarray, start: np.ndarray, frames: np.ndarray, power: float = 0.7, rounds: int = ROUNDS) -> np.ndarray:
    """枠連のオッズに合う強さ。同じ枠の中の馬どうしの比は、始めの強さ（単勝の確率）の比のままにする（枠連からは分けられない）。"""
    share = shares(odds)
    known = share > 0
    index = np.arange(share.shape[1])
    target = share.sum(axis=2) + share.sum(axis=1)          # 同じ枠どうしの組は2頭分として数える
    member = (frames[:, :, None] == np.arange(1, share.shape[1] + 1)[None, None, :]).astype(float)
    strength = start / np.clip(start.sum(axis=1, keepdims=True), FLOOR, None)
    for _ in range(rounds):
        model = np.where(known, bracket_pairs(strength, frames, len(index)), 0.0)
        model = model / np.clip(model.sum(axis=(1, 2), keepdims=True), FLOOR, None)
        side = model.sum(axis=2) + model.sum(axis=1)
        ratio = np.where((side > 0) & (target > 0), np.clip(target, FLOOR, None) / np.clip(side, FLOOR, None), 1.0) ** power
        strength = strength * np.where(member.sum(axis=2) > 0, (member * ratio[:, None, :]).sum(axis=2), 1.0)
        strength = strength / np.clip(strength.sum(axis=1, keepdims=True), FLOOR, None)
    return strength


def strength_from_place(odds: np.ndarray, start: np.ndarray, paid: np.ndarray, power: float = 1.0, rounds: int = ROUNDS) -> np.ndarray:
    """複勝のオッズ（レース × 馬）に合う強さ。払戻の対象は ``paid`` 着まで。

    複勝のオッズは、ほかにどの馬が来たかで変わる（下限と上限がある）。ここでは下限と上限の間の1つの値を渡してもらい、その逆数の割合が、3着以内の確率の割合と同じと見る。
    """
    target = shares(odds)
    strength = np.where(target > 0, start, 0.0)
    strength = strength / np.clip(strength.sum(axis=1, keepdims=True), FLOOR, None)
    for _ in range(rounds):
        model = np.where(target > 0, place(strength, paid), 0.0)
        strength = _update(strength, target, model / np.clip(model.sum(axis=1, keepdims=True), FLOOR, None), power)
    return strength


def trio(strength: np.ndarray) -> np.ndarray:
    """順番を問わない3頭の組の確率（a < b < c の所だけ）。"""
    three = trifecta(strength)
    total = sum(np.transpose(three, (0, *[axis + 1 for axis in order])) for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    index = np.arange(strength.shape[1])
    keep = (index[:, None, None] < index[None, :, None]) & (index[None, :, None] < index[None, None, :])
    return np.where(keep[None], total, 0.0)


def strength_from_trio(odds: np.ndarray, start: np.ndarray, power: float = 0.6, rounds: int = ROUNDS) -> np.ndarray:
    """3連複のオッズ（レース × 馬 × 馬 × 馬の a < b < c の所）に合う強さ。"""
    def marginal(share: np.ndarray) -> np.ndarray:
        return share.sum(axis=(2, 3)) + share.sum(axis=(1, 3)) + share.sum(axis=(1, 2))

    share = shares(odds)
    known, target = share > 0, marginal(share)
    strength = np.where(target > 0, start, 0.0)
    strength = strength / np.clip(strength.sum(axis=1, keepdims=True), FLOOR, None)
    for _ in range(rounds):
        model = np.where(known, trio(strength), 0.0)
        model = model / np.clip(model.sum(axis=(1, 2, 3), keepdims=True), FLOOR, None)
        strength = _update(strength, target, marginal(model), power)
    return strength
