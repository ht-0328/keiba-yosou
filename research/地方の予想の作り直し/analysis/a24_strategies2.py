"""単勝1点の均等買いとは形の違う買い方を、まとめて確かめる（作る期間と選ぶ期間）。

    uv run python "research/地方の予想の作り直し/analysis/a24_strategies2.py" 12

どの買い方も、ここに書いた形のまま1回ずつ数える（線を動かして良い所を探さない。線を変えた比べは別の表にする）。
- 賭け金を割安さに合わせる（ケリーの割合に比例）／期待値の高い馬を全部買う
- 危険な人気馬（消）のいるレースで、消を外した組を買う（馬連・ワイド・3連複・3連単）
- 予想の本命が強いレースで、本命から流す（馬単・3連単）
- 混戦のレースで、予想の上位のボックス（3連複）
- 穴馬（☆）の複勝と、本命とのワイド
- 予想の本命が人気薄のレースで、単勝と複勝
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/24-形の違う買い方.md と data/strategies2-K<K>.parquet。
"""

from __future__ import annotations

import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a14_marks  # noqa: E402
import a16_strategies  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

HEAD = ["買い方", "期間", "買ったレース", "購入率", "1日の購入レース", "1レースの点数", "レースの的中率", "回収率", "上位5件を除いた回収率", "最大連敗", "回収率の 95% の幅"]
EMPTY = pd.DataFrame(columns=["race_id", "ticket", "a", "b", "c", "stake"])


def single(rows: pd.DataFrame, ticket: str, stake: float | pd.Series = 100.0) -> pd.DataFrame:
    """馬1頭の券種（単勝・複勝）の買い目。"""
    return pd.DataFrame({"race_id": rows["race_id"].to_numpy(), "ticket": ticket, "a": rows["horse_no"].to_numpy(), "b": 0, "c": 0,
                         "stake": stake if np.isscalar(stake) else np.asarray(stake)})


def groups(rows: pd.DataFrame) -> dict[str, list[int]]:
    """レースごとの馬番の並び（``rows`` の並びのまま）。"""
    return {race: part["horse_no"].astype(int).tolist() for race, part in rows.groupby("race_id", sort=False)}


def combos(picked: dict[str, list[int]], ticket: str, size: int, ordered: bool = False) -> pd.DataFrame:
    """レースごとの馬の集まりから、ボックスの買い目（``size`` 頭の組。``ordered`` なら並びも全部）。"""
    rows = []
    for race, nos in picked.items():
        if len(nos) < size:
            continue
        for combo in (permutations(nos, size) if ordered else combinations(sorted(nos), size)):
            rows.append((race, ticket, *combo, *[0] * (3 - size), 100.0))
    return pd.DataFrame(rows, columns=EMPTY.columns) if rows else EMPTY.copy()


def formation(firsts: dict[str, list[int]], seconds: dict[str, list[int]], thirds: dict[str, list[int]] | None, ticket: str) -> pd.DataFrame:
    """フォーメーション（1着の候補 → 2着の候補 → 3着の候補。同じ馬は重ねない）。"""
    rows = []
    for race, heads in firsts.items():
        for first in heads:
            for second in seconds.get(race, []):
                if second == first:
                    continue
                if thirds is None:
                    rows.append((race, ticket, first, second, 0, 100.0))
                    continue
                for third in thirds.get(race, []):
                    if third not in (first, second):
                        rows.append((race, ticket, first, second, third, 100.0))
    return pd.DataFrame(rows, columns=EMPTY.columns) if rows else EMPTY.copy()


def top(rows: pd.DataFrame, count: int, by: str = "pw") -> pd.DataFrame:
    ordered = rows.sort_values(["race_id", by], ascending=[True, False])
    return ordered[ordered.groupby("race_id").cumcount() < count]


def build(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """買い方の名前 → 買い目の表。"""
    table = a14_marks.role_marks(table)
    value = table[(table["pw"] >= 0.05) & (table["ev"] >= 1.15)]
    best = value.loc[value.groupby("race_id")["ev"].idxmax()]
    # ケリーの割合 = (期待値 − 1) ÷ (締め切りのオッズの見込み − 1)。賭け金はこの割合に比例（平均が 100 円になるようにそろえる）
    odds_hat = (value["win"] * np.exp(value["drift_full"].clip(-1.5, 1.5))).clip(lower=1.1)
    kelly = ((value["ev"] - 1.0) / (odds_hat - 1.0)).clip(lower=0.0)
    sets = {
        "期待値の高い馬のうち1頭の単勝（均等・B と同じ）": single(best, "単勝"),
        "期待値の高い馬を全部、単勝（均等）": single(value, "単勝"),
        "期待値の高い馬を全部、単勝（賭け金は割安さに比例）": single(value, "単勝", 100.0 * kelly / kelly.mean()),
        "期待値の高い馬を全部、単勝（賭け金は勝つ確率に比例）": single(value, "単勝", 100.0 * value["pw"] / value["pw"].mean()),
    }
    # 危険な人気馬（消）のいるレース: 消を外した、勝つ確率の高い順
    danger_races = set(table.loc[table["mark"] == "消", "race_id"])
    safe = table[table["race_id"].isin(danger_races) & (table["mark"] != "消")]
    sets["消のいるレース: 予想1位の単勝"] = single(top(safe, 1), "単勝")
    sets["消のいるレース: 消を外した上位3頭の馬連ボックス（3点）"] = combos(groups(top(safe, 3)), "馬連", 2)
    sets["消のいるレース: 消を外した上位3頭のワイドボックス（3点）"] = combos(groups(top(safe, 3)), "ワイド", 2)
    sets["消のいるレース: 消を外した上位4頭の3連複ボックス（4点）"] = combos(groups(top(safe, 4)), "3連複", 3)
    sets["消のいるレース: 消を外した上位3頭の3連単ボックス（6点）"] = combos(groups(top(safe, 3)), "3連単", 3, ordered=True)
    sets["消のいるレース: 消を外した上位5頭の3連複ボックス（10点）"] = combos(groups(top(safe, 5)), "3連複", 3)
    # 予想の本命が強いレース（勝つ確率 45% 以上で、市場の確率以上）
    first = top(table, 1)
    strong = set(first.loc[(first["pw"] >= 0.45) & (first["edge"] >= 1.0), "race_id"])
    inside = table[table["race_id"].isin(strong)]
    heads, seconds, thirds = groups(top(inside, 1)), groups(top(inside, 3)), groups(top(inside, 4))
    sets["本命が強いレース: 本命 → 2・3位の馬単（2点）"] = formation(heads, seconds, None, "馬単")
    sets["本命が強いレース: 本命 → 2・3位 → 2〜4位の3連単（4点）"] = formation(heads, seconds, thirds, "3連単")
    # 混戦のレース（買う時刻の1番人気の支持が 25% 以下・10頭以上）
    mixed = table[(table["m_top1"] <= 0.25) & (table["m_field"] >= 10)]
    sets["混戦のレース: 予想の上位5頭の3連複ボックス（10点）"] = combos(groups(top(mixed, 5)), "3連複", 3)
    sets["混戦のレース: 期待値の上位3頭のワイドボックス（3点）"] = combos(groups(top(mixed[mixed["pw"] >= 0.05], 3, "ev")), "ワイド", 2)
    # 穴馬（☆）
    star = table[table["mark"] == "☆"]
    sets["☆ の複勝"] = single(star, "複勝")
    pair = star[["race_id", "horse_no"]].merge(first[["race_id", "horse_no"]].rename(columns={"horse_no": "top"}), on="race_id")
    sets["☆ と ◎ のワイド（1点）"] = pd.DataFrame({"race_id": pair["race_id"], "ticket": "ワイド", "a": pair["horse_no"], "b": pair["top"], "c": 0, "stake": 100.0})
    # 予想の本命が人気薄（買う時刻の4番人気以下）
    upset = first[first["m_rank"] >= 4]
    sets["予想1位が4番人気以下のレース: その馬の単勝"] = single(upset, "単勝")
    sets["予想1位が4番人気以下のレース: その馬の複勝"] = single(upset, "複勝")
    # 予想1位の馬を、市場の見立てとの差で分ける
    sets["予想1位が市場より 1.3 倍以上高い: 単勝"] = single(first[first["edge"] >= 1.3], "単勝")
    sets["予想1位 → 2・3位の馬単（全レース・2点）"] = formation(groups(top(table, 1)), groups(top(table, 3)), None, "馬単")
    sets["予想の上位3頭の3連単ボックス（全レース・6点）"] = combos(groups(top(table, 3)), "3連単", 3, ordered=True)
    return sets


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    pay = frame.payouts()
    rows, records = [], []
    for period in ("作る", "選ぶ"):
        table = a14_marks.prepare(a16_strategies.prepare(frame.deck(offset, period), ("full",)), "full")
        universe, gone = frame.universe(table), frame.refunds(table)
        for name, bets in build(table).items():
            if bets.empty:
                rows.append([name, period, 0] + ["－"] * 8)
                continue
            done = settle.settle(bets, pay, gone)
            result = settle.summary(done, universe)
            edges = settle.interval(settle.day_frame(done, universe))
            rows.append([name, period, f"{int(result['購入レース']):,}", common.pct(result["購入率"]), f"{result['1日の購入レース']:.2f}", f"{result['平均点数']:.1f}",
                         common.pct(result["レースの的中率"]), common.pct(result["回収率"]), common.pct(result["払戻の上位5件を除いた回収率"]), f"{int(result['最大連敗'])}",
                         "〜".join(common.pct(edge, 0) for edge in edges)])
            records.append({"name": name, "period": period, **result})
    order = {name: at for at, name in enumerate(dict.fromkeys(row[0] for row in rows))}
    rows.sort(key=lambda row: (order[row[0]], row[1] != "作る"))          # 買い方ごとに、作る期間・選ぶ期間の順に並べる
    out = [f"# 形の違う買い方（発走 {offset} 分前・予想 full）", "",
           "1点 100 円（賭け金を変える買い方は、平均が 100 円）。払戻は確定の値。線はここに書いた形のまま（良い線を探していない）。最後の評価の期間は含めていない。", "",
           common.table(HEAD, rows), ""]
    (common.REPORTS / "24-形の違う買い方.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(records).to_parquet(common.DATA / f"strategies2-K{offset}.parquet", index=False)
    print("\n".join(out))


if __name__ == "__main__":
    main()
