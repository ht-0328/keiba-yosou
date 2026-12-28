"""条件ごとの成績の差が、偶然で出る大きさかを見る部品。

条件と成績に関係が無い世界を、レースの成績を期間の中で入れ替えて作り、本当の区分と比べる（レースの条件だけ。同じレースの組は、いつも一緒に動かす）。
- ``counts`` … 3期間とも同じ向きの区分の数（たくさん見れば、偶然だけでもいくつか出る）
- ``standouts`` … 3期間とも同じ向きの区分のうち、いちばん目立つもの。たくさん見たうちの1番として比べる
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import runs  # noqa: F401
import slices


@dataclass(frozen=True)
class Shuffled:
    """区分ごとの、残りの組との回収率の差（本当と、入れ替えた世界）。"""

    names: list[tuple[str, str]]                            # （条件, 区分）
    real: np.ndarray                                        # 期間 × 区分
    worlds: np.ndarray                                      # 期間 × 区分 × 回


def gaps(grid: np.ndarray, stake: np.ndarray, paid: np.ndarray, order: np.ndarray) -> np.ndarray:
    """区分 × 回 の、回収率の差。``order`` はレースの並べ替え（レース × 回）。"""
    spent, back = grid @ stake[order], grid @ paid[order]
    return slices.rate(back, spent) - slices.rate(paid.sum() - back, stake.sum() - spent)


def shuffled(bets: pd.DataFrame, cuts: dict[str, slices.Cut], rounds: int = 4000, seed: int = 1228) -> Shuffled:
    """どの期間にも ``slices.FEW`` レース以上ある区分だけを見る。"""
    some = bets[bets["stake"] > 0]
    races = some.groupby("race_id", sort=False).agg(期間=("期間", "first"), stake=("stake", "sum"), paid=("paid", "sum"))
    first = some.drop_duplicates("race_id").set_index("race_id").reindex(races.index)
    codes = pd.concat({name: pd.get_dummies(cut.label(first)) for name, cut in cuts.items()}, axis=1).astype(float)
    inside = [(races["期間"] == period).to_numpy() for period in slices.PERIODS]
    codes = codes.loc[:, np.all([(codes[now].sum() >= slices.FEW).to_numpy() for now in inside], axis=0)]
    rng, real, worlds = np.random.default_rng(seed), [], []
    for now in inside:
        grid, stake, paid = codes.to_numpy()[now].T, races["stake"].to_numpy()[now], races["paid"].to_numpy()[now]
        real.append(gaps(grid, stake, paid, np.arange(len(stake))[:, None])[:, 0])
        worlds.append(gaps(grid, stake, paid, np.argsort(rng.random((rounds, len(stake))), axis=1).T))
    return Shuffled(list(codes.columns), np.array(real), np.array(worlds))


def counts(found: Shuffled) -> tuple[np.ndarray, np.ndarray]:
    """入れ替えた世界での、（3期間とも良い区分の数, 3期間とも悪い区分の数）の並び。"""
    return (found.worlds > 0).all(axis=0).sum(axis=0), (found.worlds <= 0).all(axis=0).sum(axis=0)


def standouts(found: Shuffled) -> pd.DataFrame:
    """3期間とも同じ向きの区分。``差`` は、3期間のうち、いちばん差の小さい期間の値。``割合`` は、関係の無い世界で、見た区分のどれかがこれより目立つ割合。"""
    rows = []
    for title, real, worlds in ((slices.GOOD, found.real.min(axis=0), found.worlds.min(axis=0)), (slices.BAD, -found.real.max(axis=0), -found.worlds.max(axis=0))):
        best = worlds.max(axis=0)
        rows += [{"向き": title, "条件": name[0], "区分": name[1], "差": value if title == slices.GOOD else -value, "割合": float((best >= value).mean())} for name, value in zip(found.names, real) if value > 0]
    return pd.DataFrame(rows, columns=["向き", "条件", "区分", "差", "割合"]).sort_values("割合", kind="stable").reset_index(drop=True)
