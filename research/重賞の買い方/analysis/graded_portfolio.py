"""重賞専用の補正を全組に掛けてから、券種ごとに正規化して買い目を比較する。"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 券種 → 頭数、順序あり、組の確率の下限
KINDS = {"馬連": (2, False, 0.01), "馬単": (2, True, 0.005), "3連複": (3, False, 0.005), "3連単": (3, True, 0.002)}


def board(con, kind: str, path, horses: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """保存した過去の組の表。消を除く前に各券種の全組を使って分母を作る。"""
    count, ordered, floor = KINDS[kind]
    folds = pd.DataFrame([dict(fold=k, **{"w_" + name: value for name, value in v[kind].items()}) for k, v in weights.items() if kind in v])
    con.register("blend", folds)
    con.register("horses", horses)
    con.read_parquet(str(path)).create_view("pool", replace=True)
    positions = range(1, count + 1)
    joins = " ".join(f"JOIN horses a{i} ON rid=a{i}.race_id::bigint AND h{i}=a{i}.horse_no" for i in positions)
    ratio = "+".join(f"ln({'rw' if i == 1 and ordered else 'rt'}{i})" for i in positions)
    correction = "+".join(f"a{i}.{'win_edge' if i == 1 and ordered else 'place_edge'}" for i in positions)
    excluded = " OR ".join(f"a{i}.excluded" for i in positions)
    support = "+".join(f"a{i}.special_score" for i in positions)
    code = "||".join(f"lpad(h{i}::varchar,2,'0')" for i in positions)
    valid = " AND ".join(f"rt{i}>0 AND rw{i}>0" for i in positions)
    return (
        con.execute(f"""
        WITH raw AS (
          SELECT rid, {code} AS combo, odds, coalesce(payout,0) AS paid, ({excluded}) AS excluded,
                 {support} AS fallback_score, {correction} AS edge,
                 w_own*ln(greatest(q,1e-9))+w_trifecta*ln(greatest(t,1e-9))+
                 w_harville*ln(greatest(hv,1e-9))+w_ratio*({ratio}) AS base
          FROM pool JOIN blend USING(fold) {joins}
          WHERE {valid} AND odds>0 AND q IS NOT NULL AND hv IS NOT NULL AND t IS NOT NULL
        ), normalized AS (
          SELECT *, exp(base)/sum(exp(base)) OVER w AS p0,
                 exp(base+edge*0.5)/sum(exp(base+edge*0.5)) OVER w AS p1,
                 exp(base+edge)/sum(exp(base+edge)) OVER w AS p2
          FROM raw WINDOW w AS (PARTITION BY rid)
        )
        SELECT rid::varchar AS race_id, combo, odds, paid, fallback_score,p0,p1,p2
        FROM normalized WHERE NOT excluded AND odds<=1000 AND greatest(p0,p1,p2)>={floor}
        ORDER BY race_id,combo
    """)
        .df()
        .assign(kind=kind, floor=floor)
    )


def standard(pool: pd.DataFrame) -> pd.DataFrame:
    """従来の重賞2券種。通知の金額で比較。"""
    eligible = pool[pool.p0 >= pool.floor].copy()
    eligible["ev"] = eligible.p0 * eligible.odds
    bets = []
    for kind, limit, yen in (("3連複", 5, 200), ("3連単", 10, 100)):
        ok = eligible[(eligible.kind == kind) & (eligible.ev >= 1)]
        top = ok.sort_values("ev", ascending=False, kind="stable").groupby("race_id").head(limit)
        bets.append(top.assign(stake=yen))
    return pd.concat(bets)


def baseline(pool: pd.DataFrame) -> pd.DataFrame:
    """通常の組がない場合は前走別補正の3連複1点。"""
    normal = standard(pool)
    eligible = pool[pool.p0 >= pool.floor]
    left = eligible[(eligible.kind == "3連複") & ~eligible.race_id.isin(normal.race_id)]
    extra = left.sort_values(["fallback_score", "p0", "combo"], ascending=[False, False, True]).drop_duplicates("race_id")
    return pd.concat([normal, extra.assign(stake=200)])


def supplement(pool: pd.DataFrame) -> pd.DataFrame:
    """通常2券種が両方とも残らなかったときだけ、専用モデルで5券種の最上位1点を選ぶ。"""
    normal = standard(pool)
    left = pool[~pool.race_id.isin(normal.race_id)]
    extra = choose(left, 2, (*KINDS, "単勝"), 1)
    return pd.concat([normal.assign(extra=False), extra.assign(extra=True)], ignore_index=True)


def choose(pool: pd.DataFrame, strength: int, kinds: tuple[str, ...], points: int) -> pd.DataFrame:
    """期待値1以上を上限まで。全重賞参加のため届かない場合も最上位を1点。"""
    p = pool[f"p{strength}"]
    eligible = pool[(p >= pool.floor) & pool.kind.isin(kinds)].copy()
    eligible["ev"] = eligible[f"p{strength}"] * eligible.odds
    ranked = eligible.sort_values(["ev", "kind", "combo"], ascending=[False, True, True])
    rank = ranked.groupby("race_id").cumcount()
    return ranked[(rank == 0) | ((rank < points) & (ranked.ev >= 1))].assign(stake=100)


def daily(bets: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"day": bets.race_id.str[:8], "stake": bets.stake, "back": bets.stake * bets.paid / 100}).groupby("day").sum()


def summary(bets: pd.DataFrame) -> dict:
    """開催日単位で再標本化。高配当1件への依存も確認する。"""
    if bets.empty:
        raise ValueError("対象の買い目がありません")
    days = daily(bets)
    stake, back = days.sum()
    rng = np.random.default_rng(108)
    samples = rng.integers(len(days), size=(2000, len(days)))
    rates = days.back.to_numpy()[samples].sum(1) / days.stake.to_numpy()[samples].sum(1)
    return {
        "購入レース": bets.race_id.nunique(),
        "点数": len(bets),
        "的中レース": bets.loc[bets.paid > 0, "race_id"].nunique(),
        "投資円": stake,
        "払戻円": back,
        "回収率": back / stake,
        "下限5%": np.quantile(rates, 0.05),
        "上限95%": np.quantile(rates, 0.95),
        "最大払戻日を除く回収率": (back - days.back.max()) / (stake - days.loc[days.back.idxmax(), "stake"]) if len(days) > 1 else np.nan,
    }
