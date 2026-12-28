"""買う時刻のオッズ（単勝・複勝・枠連、あれば馬連）から、券種の組ごとの材料を作る。学習・確かめ・本番の1レースが、同じこの部品を使う。

- まず、券種ごとのオッズから馬ごとの強さを読む（前の研究の pools.py。どれも合計 1 の「勝つ確率」の形）。
- 次に、強さと着順の指数から、券種の組ごとの市場の割合を作り、その log を材料にする。複勝・枠連・馬連から読んだものは、単勝から読んだものとの差（log の差）で入れる。売られていない券種の差は 0。
- 枠連・馬連・複勝は、その券種そのもののオッズの割合も、差として直接入れる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import pool_paths  # noqa: F401
import base
import pools
import raw_odds

HORSES, FRAMES = raw_odds.HORSES, raw_odds.FRAMES
TINY = 1e-9
#: 券種の間の差（log）の上下の限り。単勝 1.0〜1.2 倍のレースで、読み取った強さが極端になるのを防ぐ。
LIMIT = 1.5
#: 券種ごとの材料の名前（この順に並ぶ）。
COMMON = ("単勝から", "複勝との差", "枠連との差", "馬連との差", "曲がり", "馬番の近さ")
EXTRA = {"単勝": (), "複勝": ("複勝そのもの", "下限と上限の幅"), "枠連": ("枠連そのもの", "ゾロ目"), "枠単": ("枠連そのもの", "ゾロ目", "1着の強さ"), "馬連": ("馬連そのもの",), "馬単": ("馬連そのもの", "1着の強さ"),
         "ワイド": ("馬連そのもの",), "3連複": (), "3連単": ("1着の強さ",)}


def names(ticket: str) -> tuple[str, ...]:
    return COMMON + EXTRA[ticket]


def without_quinella(ticket: str, x: np.ndarray) -> np.ndarray:
    """馬連から読んだ材料を 0 にした写し（馬連の無いレースと同じ形）。"""
    out = x.copy()
    out[:, [at for at, name in enumerate(names(ticket)) if name.startswith("馬連")]] = 0.0
    return out


@dataclass
class Board:
    """1つ以上のレースの、馬ごとの強さ（レース × 18）。いない馬は 0。"""

    strengths: dict[str, np.ndarray]        # 単勝・複勝・枠連・馬連
    place: np.ndarray                       # 複勝のオッズ（下限と上限の間）の割合
    width: np.ndarray                       # log(上限 ÷ 下限)
    bracket: np.ndarray                     # 枠連のオッズの割合（8 × 8 の上三角）
    quinella: np.ndarray                    # 馬連のオッズの割合（18 × 18 の上三角）
    frames: np.ndarray
    paid: np.ndarray                        # 複勝の対象の着順

    def has_quinella(self) -> np.ndarray:
        """レースごとの、馬連のオッズがあるか。"""
        return self.quinella.any(axis=(1, 2))


def paid_places(count: np.ndarray) -> np.ndarray:
    return np.where(count >= 8, 3, 2)


def board(win: np.ndarray, low: np.ndarray, high: np.ndarray, bracket: np.ndarray, quinella: np.ndarray | None, frames: np.ndarray) -> Board:
    """オッズの表（いない所は NaN）→ 強さ。複勝・枠連・馬連の無いレースは、単勝から読んだ強さのまま。"""
    start = pools.shares(win)
    paid = paid_places((start > 0).sum(axis=1))
    middle = np.sqrt(low * high)
    good = np.isfinite(middle).sum(axis=1) == (start > 0).sum(axis=1)
    middle = np.where(good[:, None], middle, np.nan)
    strengths = {"単勝": start, "複勝": start.copy(), "枠連": start.copy(), "馬連": start.copy()}
    if good.any():
        strengths["複勝"][good] = strength_from_place(middle[good], start[good], paid[good])
    sold = np.isfinite(bracket).any(axis=(1, 2))
    if sold.any():
        strengths["枠連"][sold] = pools.strength_from_brackets(bracket[sold], start[sold], frames[sold])
    if quinella is None:
        quinella = np.full((len(win), HORSES, HORSES), np.nan)
    known = np.isfinite(quinella).any(axis=(1, 2))
    if known.any():
        read = pools.strength_from_pairs(quinella[known], start[known])
        strengths["馬連"][known] = np.where((read <= 0) & (start[known] > 0), start[known] * 0.5, read)
    width = np.where(np.isfinite(low) & (low > 0), np.log(np.where(np.isfinite(high), high, 1.0) / np.where(np.isfinite(low) & (low > 0), low, 1.0)), 0.0)
    return Board(strengths, pools.shares(middle), width, pools.shares(bracket), pools.shares(quinella), frames, paid)


def place_share(strength: np.ndarray, paid: np.ndarray) -> np.ndarray:
    """2着以内・3着以内に来る確率（馬ごと。前の研究の pools.place と同じ答えを、3頭の組の表を作らずに出す）。"""
    pair = pools.exacta(strength)
    ratio = pair / np.clip(1.0 - strength[:, :, None] - strength[:, None, :], TINY, None)
    third = strength * (ratio.sum(axis=(1, 2))[:, None] - ratio.sum(axis=2) - ratio.sum(axis=1))
    return pair.sum(axis=2) + pair.sum(axis=1) + np.where(paid[:, None] >= 3, third, 0.0)


def strength_from_place(odds: np.ndarray, start: np.ndarray, paid: np.ndarray, rounds: int = pools.ROUNDS) -> np.ndarray:
    """複勝のオッズに合う強さ（前の研究の pools.strength_from_place と同じ手順）。"""
    target = pools.shares(odds)
    strength = np.where(target > 0, start, 0.0)
    strength = strength / np.clip(strength.sum(axis=1, keepdims=True), pools.FLOOR, None)
    for _ in range(rounds):
        model = np.where(target > 0, place_share(strength, paid), 0.0)
        strength = pools._update(strength, target, model / np.clip(model.sum(axis=1, keepdims=True), pools.FLOOR, None), 1.0)
    return strength


def lane_bonus(values: list[float]) -> np.ndarray:
    """馬番の差 1・2・3 の馬どうしが、続けて来やすい分（log）を、馬番 × 馬番の表にする。"""
    gap = np.abs(np.arange(HORSES)[:, None] - np.arange(HORSES)[None, :])
    return sum(value * (gap == distance) for distance, value in enumerate(values, 1))


def order_tables(strength: np.ndarray, power: dict, three: bool, lanes: bool = True) -> np.ndarray:
    """強さ（レース × 18。いない馬は 0）→ 1・2（・3）着の組の確率。

    2着・3着は、残りの馬の「勝つ確率の何乗」の割合。さらに ``lanes`` なら、先に来た馬と馬番の近い馬を、対象ごとに決めた分だけ来やすくする
    （ばんえいは走る道が分かれていて、隣の道どうしは馬場が似る）。どちらも、1着の確率は変えない。
    """
    first = strength ** power["first"]
    first = first / np.clip(first.sum(axis=1, keepdims=True), TINY, None)
    index = np.arange(HORSES)
    second = np.where(first > 0, first ** power["second"], 0.0)
    weight = np.broadcast_to(second[:, None, :], (len(first), HORSES, HORSES)).copy()
    if lanes:
        weight *= np.exp(lane_bonus(power["near_second"]))[None]
    weight[:, index, index] = 0.0
    pair = first[:, :, None] * weight / np.clip(weight.sum(axis=2, keepdims=True), 1e-300, None)
    if not three:
        return pair
    third = np.where(first > 0, first ** power["third"], 0.0)
    near = np.exp(lane_bonus(power["near_third"])) if lanes else np.ones((HORSES, HORSES))
    np.fill_diagonal(near, 0.0)          # 同じ馬が2つの着順を取らない
    total = np.einsum("rk,ik,jk->rij", third, near, near, optimize=True)
    scale = pair / np.clip(total, 1e-300, None)
    return scale[:, :, :, None] * near[None, :, None, :] * near[None, None, :, :] * third[:, None, None, :]


def market(ticket: str, strength: np.ndarray, frames: np.ndarray, paid: np.ndarray, power: dict, lanes: bool = False) -> np.ndarray:
    """その券種の組ごとの確率（単勝・複勝はレース × 18、2頭の券種はレース × n × n、3頭の券種はレース × 18³）。順番の無い券種は、番号の小さい順の所を使う。"""
    if ticket == "単勝":
        first = strength ** power["first"]
        return first / np.clip(first.sum(axis=1, keepdims=True), TINY, None)
    if ticket in ("馬単", "馬連", "枠連", "枠単"):
        pair = order_tables(strength, power, three=False, lanes=lanes)
        if ticket in base.FRAME_TICKETS:
            member = (frames[:, :, None] == np.arange(1, FRAMES + 1)[None, None, :]).astype(float)
            pair = np.einsum("rij,ria,rjb->rab", pair, member, member, optimize=True)
        if ticket in ("馬単", "枠単"):
            return pair
        both = pair + np.swapaxes(pair, 1, 2)
        index = np.arange(pair.shape[1])
        both[:, index, index] = pair[:, index, index]
        return both
    order = order_tables(strength, power, three=True, lanes=lanes)
    if ticket == "3連単":
        return order
    if ticket == "複勝":
        third = order.sum(axis=(1, 2)) * (paid >= 3)[:, None]
        return order.sum(axis=(2, 3)) + order.sum(axis=(1, 3)) + third
    trio = sum(np.transpose(order, (0, *[axis + 1 for axis in axes])) for axes in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    return trio if ticket == "3連複" else trio.sum(axis=3)


def log_at(values: np.ndarray, place: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.log(np.clip(values[place], TINY, None))


def direct_gap(values: np.ndarray, place: tuple[np.ndarray, ...], start: np.ndarray) -> np.ndarray:
    """その券種そのもののオッズの割合との差。オッズの無い組は 0。"""
    seen = values[place]
    return np.where(seen > 0, np.clip(np.log(np.clip(seen, TINY, None)) - start, -LIMIT, LIMIT), 0.0)


def rows(ticket: str, use: Board, power: dict, race: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """組（race は表の中の行の番号・a b c は馬番か枠番）ごとの材料。列は ``names(ticket)`` の順。"""
    size = base.SIZE[ticket]
    place = (race, *[np.asarray(one, dtype=int) - 1 for one in (a, b, c)[:size]])
    logs = {}
    for source, strength in use.strengths.items():
        same = source != "単勝" and np.array_equal(strength, use.strengths["単勝"])
        logs[source] = logs["単勝"] if same else log_at(market(ticket, strength, use.frames, use.paid, power), place)
    start = logs["単勝"]
    if ticket in ("複勝", "ワイド"):          # 合計が 1 でない券種は、割合にそろえるための定数を引く（複勝 2〜3・ワイド 3）
        start = start - np.log(use.paid[race] if ticket == "複勝" else 3.0)
    near = log_at(market(ticket, use.strengths["単勝"], use.frames, use.paid, power, lanes=True), place) - logs["単勝"] if ticket != "単勝" else np.zeros(len(race))
    columns = [start, *[np.clip(logs[source] - logs["単勝"], -LIMIT, LIMIT) for source in ("複勝", "枠連", "馬連")], start ** 2 / 10.0, near]
    low, high = (np.minimum(place[1], place[2]), np.maximum(place[1], place[2])) if size >= 2 else (None, None)
    for name in EXTRA[ticket]:
        if name == "複勝そのもの":
            columns.append(direct_gap(use.place, place, start))
        elif name == "下限と上限の幅":
            columns.append(use.width[place])
        elif name == "枠連そのもの":
            base_log = logs["単勝"] if ticket == "枠連" else log_at(market("枠連", use.strengths["単勝"], use.frames, use.paid, power), (race, low, high))
            columns.append(direct_gap(use.bracket, (race, low, high), base_log))
        elif name == "ゾロ目":
            columns.append((low == high).astype(float))
        elif name == "馬連そのもの":
            base_log = logs["単勝"] if ticket == "馬連" else log_at(market("馬連", use.strengths["単勝"], use.frames, use.paid, power), (race, low, high))
            columns.append(direct_gap(use.quinella, (race, low, high), base_log))
        elif name == "1着の強さ":
            columns.append(log_at(_head(ticket, use), place[:2]))
    return np.stack(columns, axis=1)


def _head(ticket: str, use: Board) -> np.ndarray:
    strength = use.strengths["単勝"]
    if ticket != "枠単":
        return strength
    member = (use.frames[:, :, None] == np.arange(1, FRAMES + 1)[None, None, :]).astype(float)
    return (strength[:, :, None] * member).sum(axis=1)
