"""人気の無い馬（買う時刻の単勝で7番人気以下）を含む組と、含まない組を比べる部品。

買った組は数が少ないので、買わなかった組も入れた全部の組（relation.whole）を、期待値の帯ごとに比べる。
同じ帯で払戻が違えば、期待値の見込みが、その分だけ外れている。どこで外れるか（期待値の作り方・当たりの数・払戻の見込み）は ``why`` で分ける。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import runs  # noqa: F401
import slices

FROM = 7                              # ここから下の人気を「人気の無い馬」とする（条件の切り分けの「7番人気以下」と同じ境目）
DEEPEST = "いちばん下の人気"
BANDS = {"0.6〜1.0": (0.6, 1.0), "1.0〜1.25": (1.0, 1.25), "1.25以上": (1.25, np.inf), "1.0以上の全部": (1.0, np.inf)}


def deepest(table: pd.DataFrame, horses: pd.DataFrame) -> np.ndarray:
    """組の馬のうち、いちばん人気の無い馬が何番人気か（買う時刻の単勝の順）。馬の表に無い馬は数えない。"""
    rank = horses.assign(rank=horses.groupby("race_id")["win"].rank(method="first")).set_index(["race_id", "horse_no"])["rank"]
    numbers = [pd.MultiIndex.from_arrays([table["race_id"], table[name].fillna(0).astype(int)]) for name in ("a", "b", "c")]
    return np.max([rank.reindex(keys).fillna(0).to_numpy(float) for keys in numbers], axis=0)


def marked(table: pd.DataFrame, horses: pd.DataFrame) -> pd.DataFrame:
    """いちばん人気の無い馬の人気の列を付けた表。"""
    return table.assign(**{DEEPEST: deepest(table, horses)})


def gap(some: pd.DataFrame, rounds: int = 1000, seed: int = 1228) -> dict[str, float]:
    """人気の無い馬を含む組と含まない組の、数・払戻の平均・その差。差の幅は、開催日を引き直した 95%。"""
    day, days = pd.factorize(some["race_id"].str[:8])
    far, back = (some[DEEPEST] >= FROM).to_numpy(), some["back"].to_numpy(float)
    sums = np.stack([np.bincount(day[side], weights=back[side], minlength=len(days)) for side in (far, ~far)])
    counts = np.stack([np.bincount(day[side], minlength=len(days)) for side in (far, ~far)])
    mean = lambda pick: slices.rate(sums[:, pick].sum(axis=-1), counts[:, pick].sum(axis=-1))
    real = mean(np.arange(len(days)))
    world = mean(np.random.default_rng(seed).integers(0, len(days), (rounds, len(days))))
    low, high = np.nanquantile(world[0] - world[1], [0.025, 0.975])
    return {"含む組": int(far.sum()), "含まない組": int((~far).sum()), "含む": real[0], "含まない": real[1], "差": real[0] - real[1], "幅の下": low, "幅の上": high}


def table_of(some: pd.DataFrame) -> pd.DataFrame:
    """期待値の帯 × 期間（と3期間まとめ）の比べ。"""
    rows = []
    for name, (low, high) in BANDS.items():
        inside = some[(some["ev"] >= low) & (some["ev"] < high)]
        for period in (*slices.PERIODS, "3期間"):
            rows.append({"帯": name, "期間": period} | gap(inside if period == "3期間" else inside[inside["期間"] == period]))
    return pd.DataFrame(rows)


def why(some: pd.DataFrame) -> dict[str, dict[str, float]]:
    """人気の無い馬を含む組・含まない組の、見込みと実際の平均。

    いまの期待値は、オッズを使う形と使わない形の期待値を掛けた平方根（n12_blend.py）なので、2つの形が食い違う組ほど「確率の平均 × 払戻の見込み」より低く出る。
    当たりの数・当たった組の払戻が、どちらの組でも見込みどおりなら、外れているのは期待値の作り方だけになる。
    """
    far, out = some[DEEPEST] >= FROM, {}
    for name, part in (("含む組", some[far]), ("含まない組", some[~far])):
        hit, plain = part["back"] > 0, part["p"].astype(float) * part["odds_hat"].astype(float)
        out[name] = {"組": len(part), "いまの期待値": part["ev"].mean(), "確率の平均×払戻の見込み": plain.mean(), "実際の払戻": part["back"].mean(),
                     "当たりの数÷見込み": slices.rate(hit.sum(), part["p"].sum()), "当たった組の払戻÷見積もり": slices.rate(part.loc[hit, "back"].sum(), part.loc[hit, "odds_hat"].sum())}
    return out
