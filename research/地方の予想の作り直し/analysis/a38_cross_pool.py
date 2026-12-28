"""券種をまたぐ情報: 馬単・3連単の確定オッズから読める「勝つ確率」と、単勝オッズのずれで、単勝を買うとどこまで取れるか（上限）。

    uv run python "research/地方の予想の作り直し/analysis/a38_cross_pool.py"

地方は単勝の売上が小さく、3連単の売上が大きい。大きい票のほうが当たっているなら、「3連単の票は高く見ているのに、単勝オッズは高いまま」の馬の単勝が得になる。
a27 は「単勝から見て安い組」を買う向きを確かめた（届かない）。ここでは逆向き（組の票から見て安い単勝を買う）を確かめる。

- 馬単から読む勝つ確率: その馬が1着の組の 1÷オッズ の合計を、レースの中で割合にする。3連単も同じ。
- 式: レースの中の勝ち馬を、log(単勝の確率)・log(馬単から読む確率)・log(3連単から読む確率) の足し算で当てる。係数は作る期間で決め、選ぶ期間で確かめる。
- 「材料を全部」の式は、確定の単勝オッズを出発点に材料を全部足した予想（a36）。これに組から読む確率を足すと、上限がどこまで上がるかも見る。
- 物差し: 勝ち馬の対数尤度／「組から読む確率 ÷ 単勝の確率」の帯ごとの単勝の回収率／式の期待値で単勝1点を買ったときの回収率。
組の確定オッズは買う時刻には見えないので、実際に買える成績ではない（上限）。発走前の組のオッズは 2026-10 からしか無い。
最後の評価の期間（2026-04〜）は読まない。出力は reports/地方の予想の作り直し/38-券種をまたぐ情報の上限.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a37_ceiling_segments  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

POOLS = {"q_exacta": "馬単", "q_trifecta": "3連単"}
FORMULAS = {"単勝だけ": ("m",), "単勝＋馬単": ("m", "q_exacta"), "単勝＋3連単": ("m", "q_trifecta"), "単勝＋馬単＋3連単": ("m", "q_exacta", "q_trifecta"), "3連単だけ": ("q_trifecta",),
            "材料を全部": ("pw",), "材料を全部＋3連単": ("pw", "q_trifecta"), "材料を全部＋馬単＋3連単": ("pw", "q_exacta", "q_trifecta")}
PICKED = ("単勝＋馬単＋3連単", "材料を全部", "材料を全部＋3連単", "材料を全部＋馬単＋3連単")
RATIO_EDGES = (0.0, 0.7, 0.85, 0.95, 1.05, 1.15, 1.3, 1.6, 99.0)
RATES = (0.10, 0.20)
P_MIN = 0.05
M_MIN = 0.03          # ずれの帯で見る馬（単勝の確率がこれ以上。極端な人気薄は、票が少なくて割合が荒れる）


def implied(ticket: str) -> pd.DataFrame:
    """組の確定オッズから読む、馬ごとの「1着になる」割合（レースの中の合計は 1）。"""
    odds = pd.read_parquet(common.DATA / f"final-odds-{ticket}.parquet", columns=["race_id", "a", "odds"])
    odds = odds[odds["odds"] > 0]
    share = (1.0 / odds["odds"]).groupby([odds["race_id"], odds["a"]]).sum().rename("share").reset_index()
    share["share"] = share["share"] / share.groupby("race_id")["share"].transform("sum")
    return share.rename(columns={"a": "horse_no"})


def load() -> pd.DataFrame:
    """作る＋選ぶの期間の、出走した馬の表（単勝の確率・組から読む確率・勝ったか・単勝の払戻）。レースの順に並べる。"""
    names = ["race_id", "horse_no", "race_date", "ran", "finish", "win_odds", "win_payout"]
    table = pd.read_parquet(common.FEATURES, columns=names, filters=[("year", ">=", 2024)])
    table = table[frame.period_mask(table["race_date"], "作る＋選ぶ") & table["ran"] & (table["win_odds"] > 0)].copy()
    inverse = 1.0 / table["win_odds"]
    table["m"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    for name, ticket in POOLS.items():
        table = table.merge(implied(ticket).rename(columns={"share": name}), on=["race_id", "horse_no"], how="left")
    table["won"] = (table["finish"] == 1).astype(int)
    known = table.groupby("race_id")[list(POOLS)].transform(lambda column: column.notna().all()).all(axis=1)
    winners = table.groupby("race_id")["won"].transform("sum")
    table = table[known & (winners == 1)].copy()
    for name in POOLS:          # 出走しなかった馬の分を除いたので、割合にし直す
        table[name] = table[name] / table.groupby("race_id")[name].transform("sum")
    table["paid"] = table["win_payout"].fillna(0) / 100.0
    _, full = a37_ceiling_segments.picks()          # 確定の単勝オッズを出発点に材料を全部足した予想（a36。乱数の種を変えた5つの平均）
    table = table.merge(full[["race_id", "horse_no", "pw"]], on=["race_id", "horse_no"], how="left")
    table = table[table.groupby("race_id")["pw"].transform(lambda column: column.notna().all())].copy()
    return table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def probability(part: pd.DataFrame, names: tuple[str, ...], weights: np.ndarray) -> np.ndarray:
    """log(確率) の重みつきの足し算を、レースの中で確率にする。``part`` はレースの順に並んでいること。"""
    score = sum(weight * np.log(part[name].clip(lower=1e-6).to_numpy(dtype=float)) for name, weight in zip(names, weights))
    return a21_softmax.group_softmax(score, a21_softmax.race_starts(part["race_id"]))


def log_likelihood(part: pd.DataFrame, p: np.ndarray) -> float:
    return float(np.log(np.clip(p[part["won"].to_numpy() == 1], 1e-9, None)).mean())


def fit(build: pd.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    """作る期間の勝ち馬の対数尤度がいちばん高くなる重み。"""
    start = np.full(len(names), 1.0 / len(names))
    return optimize.minimize(lambda weights: -log_likelihood(build, probability(build, names, weights)), start, method="Nelder-Mead").x


def cells(part: pd.DataFrame) -> list[str]:
    if len(part) < 30:
        return [f"{len(part):,}", "－", "－", "－"]
    rest = (part["paid"].sum() - part["paid"].nlargest(5).sum()) / (len(part) - 5)
    return [f"{len(part):,}", common.pct((part["paid"] > 0).mean()), common.pct(part["paid"].mean()), common.pct(rest)]


def ratio_rows(parts: dict[str, pd.DataFrame], name: str) -> list[list[str]]:
    """「組から読む確率 ÷ 単勝の確率」の帯ごとの、単勝の成績。"""
    rows = []
    for low, high in zip(RATIO_EDGES[:-1], RATIO_EDGES[1:]):
        row = [f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜"]
        for part in parts.values():
            ratio = part[name] / part["m"]
            row += cells(part[(part["m"] >= M_MIN) & (ratio >= low) & (ratio < high)])
        rows.append(row)
    return rows


def pick_rows(parts: dict[str, pd.DataFrame], column: str) -> list[list[str]]:
    """式の期待値がいちばん高い馬（確率 5% 以上）を1点。線は作る期間で購入率から決める。"""
    best = {}
    for period, part in parts.items():
        pool = part[part[column] >= P_MIN].assign(ev=lambda frame_: frame_[column] * frame_["win_odds"])
        best[period] = pool.loc[pool.groupby("race_id")["ev"].idxmax()]
    rows = []
    for rate in RATES:
        line = float(best["作る"]["ev"].nlargest(max(1, int(round(parts["作る"]["race_id"].nunique() * rate)))).min())
        row = [f"{rate:.0%}", f"{line:.2f}"]
        for period in parts:
            row += cells(best[period][best[period]["ev"] >= line])
        rows.append(row)
    return rows


def main() -> None:
    table = load()
    parts = {period: table[frame.period_mask(table["race_date"], period)].reset_index(drop=True) for period in ("作る", "選ぶ")}
    head = [f"{period}の{what}" for period in parts for what in ("点数", "的中率", "回収率", "上位5件を除く")]
    out = ["# 券種をまたぐ情報の上限（馬単・3連単の確定オッズから読む勝つ確率で、単勝を買う）", "",
           "組の確定オッズは買う時刻には見えないので、**実際に買える成績ではない（上限）**。最後の評価の期間（2026-04〜）は含めていない。", ""]
    rows = []
    for title, names in FORMULAS.items():
        weights = fit(parts["作る"], names)
        for period, part in parts.items():
            part[f"p_{title}"] = probability(part, names, weights)
        rows.append([title, "・".join(f"{name} {weight:.2f}" for name, weight in zip(names, weights)),
                     *[f"{log_likelihood(part, part[f'p_{title}'].to_numpy()):.4f}" for part in parts.values()]])
    out += ["## 勝ち馬の対数尤度（0 に近いほど良い。重みは作る期間で決めた）", "",
            "m = 単勝の確率、q_exacta = 馬単から読む確率、q_trifecta = 3連単から読む確率、pw = 確定の単勝オッズを出発点に材料を全部足した予想。", "",
            common.table(["式", "重み", *[f"{period}の対数尤度" for period in parts]], rows), ""]
    for name, ticket in POOLS.items():
        out += [f"## 「{ticket}から読む確率 ÷ 単勝の確率」の帯ごとの、単勝の成績（単勝の確率 {M_MIN:.0%} 以上の馬を全部）", "",
                common.table(["比", *head], ratio_rows(parts, name)), ""]
    for title in PICKED:
        out += [f"## 式「{title}」の期待値で単勝1点（確率 {P_MIN:.0%} 以上で、期待値がいちばん高い馬）", "",
                common.table(["購入率の線", "期待値の線", *head], pick_rows(parts, f"p_{title}")), ""]
    (common.REPORTS / "38-券種をまたぐ情報の上限.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
