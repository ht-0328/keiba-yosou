"""印の付け方を比べる（◎ の決め方ごと・印ごとの勝率／連対率／3着以内率／単勝と複勝の回収率）。作る期間と選ぶ期間。

    uv run python "research/地方の予想の作り直し/analysis/a14_marks.py" 12 full

- ◎ の決め方: 勝つ確率1位／3着以内の確率1位／能力（オッズなし）1位／そのときの1番人気／期待値1位／1番人気を除く勝つ確率1位／勝つ確率 10% 以上で期待値1位 など。
- 新しい印の案（役割で決める）: ◎ = 勝つ確率1位、○▲△△ = 勝つ確率の順、☆ = 5番人気以下で複勝圏の確率がオッズのわりに高い馬、消 = 1〜3番人気で予想が市場より大きく低い馬。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/07-印の付け方の比べ.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import frame  # noqa: E402

HEAD = ["決め方", "頭数", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率", "そのときの人気の平均", "そのときの単勝オッズの中央"]


def prepare(table: pd.DataFrame, kind: str) -> pd.DataFrame:
    table["pw"] = frame.normalize_in_race(table, f"won_{kind}")
    table["p3"] = frame.normalize_in_race(table, f"top3_{kind}", 3.0)
    table["ev"] = table["pw"] * table["win"] * np.exp(table[f"drift_{kind}"].clip(-1.5, 1.5))
    table["ev_now"] = table["pw"] * table["win"]
    table["edge"] = table["pw"] / table["m_prob"]
    for name in ("win_payout", "place_payout"):
        table[name] = table[name].fillna(0.0)
    return table


def pick(table: pd.DataFrame, score: pd.Series, allowed: pd.Series | None = None) -> pd.DataFrame:
    """レースごとに、``allowed`` の馬の中で ``score`` がいちばん高い馬。"""
    pool = table if allowed is None else table[allowed]
    return pool.loc[score.loc[pool.index].groupby(pool["race_id"]).idxmax()]


def row(name: str, chosen: pd.DataFrame) -> list[object]:
    ran = chosen[chosen["ran"]]
    if ran.empty:
        return [name, 0] + ["－"] * 7
    return [name, f"{len(ran):,}", common.pct((ran["finish"] == 1).mean()), common.pct((ran["finish"] <= 2).mean()), common.pct((ran["finish"] <= 3).mean()),
            common.pct(ran["win_payout"].sum() / (100 * len(ran))), common.pct(ran["place_payout"].sum() / (100 * len(ran))), f"{ran['m_rank'].mean():.2f}", f"{ran['win'].median():.1f}"]


def top_choices(part: pd.DataFrame) -> list[list[object]]:
    return [
        row("勝つ確率1位", pick(part, part["pw"])),
        row("3着以内の確率1位", pick(part, part["p3"])),
        row("能力（オッズなし）1位", pick(part, part["a_lgb_win"])),
        row("そのときの1番人気", part[part["m_rank"] == 1]),
        row("期待値1位（オッズの動きの予想込み）", pick(part, part["ev"])),
        row("期待値1位（そのときのオッズ）", pick(part, part["ev_now"])),
        row("1番人気を除く勝つ確率1位", pick(part, part["pw"], part["m_rank"] > 1)),
        row("勝つ確率 10% 以上で期待値1位", pick(part, part["ev"], part["pw"] >= 0.10)),
        row("勝つ確率 20% 以上で期待値1位", pick(part, part["ev"], part["pw"] >= 0.20)),
        row("勝つ確率1位で、市場より 1.1 倍以上高い", pick(part, part["pw"])[lambda t: t["edge"] >= 1.1]),
        row("勝つ確率1位で、市場より低い", pick(part, part["pw"])[lambda t: t["edge"] < 1.0]),
        row("勝つ確率1位が1番人気でない", pick(part, part["pw"])[lambda t: t["m_rank"] > 1]),
    ]


def role_marks(part: pd.DataFrame) -> pd.DataFrame:
    """役割で決める印の案を、馬ごとに付ける。"""
    part = part.copy()
    part["order"] = part.groupby("race_id")["pw"].rank(ascending=False, method="first")
    part["mark"] = ""
    part.loc[part["order"] == 1, "mark"] = "◎"
    part.loc[part["order"] == 2, "mark"] = "○"
    part.loc[part["order"] == 3, "mark"] = "▲"
    part.loc[part["order"].isin([4, 5]), "mark"] = "△"
    # 消: 1〜3番人気で、予想の勝つ確率が市場の確率の 0.7 倍より低く、印（◎○▲）に入らなかった馬
    danger = (part["m_rank"] <= 3) & (part["edge"] < 0.7) & (part["order"] > 3)
    part.loc[danger, "mark"] = "消"
    # ☆: 5番人気以下・印なしで、複勝圏の確率 ÷ 複勝オッズの下限から見た率 がいちばん高い馬（1.2 倍以上のときだけ）
    place_edge = part["p3"] * part["plo"].fillna(0)
    pool = part[(part["m_rank"] >= 5) & (part["mark"] == "") & (place_edge >= 1.2)]
    star = pool.loc[place_edge.loc[pool.index].groupby(pool["race_id"]).idxmax()].index
    part.loc[star, "mark"] = "☆"
    # 注: 残りの馬で勝つ確率がいちばん高い馬
    rest = part[part["mark"] == ""]
    note = rest.loc[rest.groupby("race_id")["pw"].idxmax()].index
    part.loc[note, "mark"] = "注"
    return part


def main() -> None:
    common.lower_priority()
    offset, kind = int(sys.argv[1]), sys.argv[2]
    table = prepare(frame.deck(offset, "作る＋選ぶ"), kind)
    out = [f"# 印の付け方の比べ（発走 {offset} 分前・予想 {kind}）", "", "回収率は確定の払戻。人気とオッズは買う時刻のもの。最後の評価の期間（2026-04〜）は含めていない。", ""]
    for period in ("作る", "選ぶ"):
        part = table[frame.period_mask(table["race_date"], period)]
        out += [f"## {period}期間（{part['race_id'].nunique():,} レース）", "", "### ◎ の決め方ごと", "", common.table(HEAD, top_choices(part)), ""]
        marked = role_marks(part)
        out += ["### 役割で決める印の案（印ごと）", "", common.table(HEAD, [row(mark, marked[marked["mark"] == mark]) for mark in ("◎", "○", "▲", "△", "☆", "注", "消")]), ""]
        base = part[part["m_rank"] <= 3]
        out += ["消 と比べるもの: " + "・".join(f"{int(rank)}番人気 勝率 {common.pct((group.loc[group['ran'], 'finish'] == 1).mean())}／3着以内 {common.pct((group.loc[group['ran'], 'finish'] <= 3).mean())}"
                                         for rank, group in base.groupby("m_rank")), ""]
        rows = []
        for low, high in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0), (1.0, 1.15), (1.15, 1.3), (1.3, 1.6), (1.6, 99)):
            rows.append(row(f"予想÷市場 {low}〜{high if high < 99 else ''}", base[(base["edge"] >= low) & (base["edge"] < high)]))
        out += ["### 1〜3番人気を、予想の勝つ確率 ÷ 市場の確率 で分けたとき", "", common.table(HEAD, rows), ""]
    (common.REPORTS / "07-印の付け方の比べ.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
