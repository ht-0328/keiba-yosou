"""買う時刻の予想（a09 の出力）の当たり具合と、単勝・複勝の期待値の帯ごとの回収率を、作る期間と選ぶ期間で出す。

    uv run python "research/地方の予想の作り直し/analysis/a10_stage2_eval.py" 12

最後の評価の期間（2026-04〜）は読まない。
出力は reports/地方の予想の作り直し/04-買う時刻の予想の当たり具合.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import frame  # noqa: E402
import walk  # noqa: E402

KINDS = ("mkt", "abl", "full")
EDGES = [0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 99]
HEAD = ["予想", "レース", "勝ち馬の対数尤度", "Brier", "Log loss", "1位の勝率", "1位の連対率", "1位の3着以内率", "1位の単勝回収率", "1位の複勝回収率", "1位の平均人気"]


def prepare(table: pd.DataFrame) -> pd.DataFrame:
    for kind in KINDS:
        table[f"pw_{kind}"] = frame.normalize_in_race(table, f"won_{kind}")
        places = np.where(table["m_field"] >= 8, 3.0, 2.0)
        raw = np.where(table["m_field"] >= 8, table[f"top3_{kind}"], table[f"top2_{kind}"])
        table[f"pp_{kind}"] = np.clip(pd.Series(raw).clip(lower=1e-6) / pd.Series(raw).clip(lower=1e-6).groupby(table["race_id"].to_numpy()).transform("sum") * places, 0, 0.98).to_numpy()
    table["pw_now"] = table["m_prob"]
    final = (1.0 / table["final_odds"]).where(table["ran"])
    table["pw_final"] = (final / final.groupby(table["race_id"]).transform("sum")).to_numpy()
    for name in ("win_payout", "place_payout"):
        table[name] = table[name].fillna(0.0)
    return table


def quality_row(name: str, part: pd.DataFrame, column: str) -> list[object]:
    p, won = part[column].to_numpy(), part["won"].to_numpy()
    brier, loss = walk.binary_scores(p, won)
    top = part.loc[part.groupby("race_id")[column].idxmax()]
    top = top[top["ran"]]
    return [name, f"{part['race_id'].nunique():,}", f"{walk.winner_log_likelihood(p, won):.4f}", f"{brier:.5f}", f"{loss:.5f}", common.pct((top["finish"] == 1).mean()),
            common.pct((top["finish"] <= 2).mean()), common.pct((top["finish"] <= 3).mean()), common.pct(top["win_payout"].sum() / (100 * len(top))),
            common.pct(top["place_payout"].sum() / (100 * len(top))), f"{top['popularity'].mean():.2f}"]


def band_rows(part: pd.DataFrame, value: np.ndarray, payout: str, races: int) -> list[list[object]]:
    """期待値の帯ごとに、全部買ったときの成績（出走しなかった馬は返還として外す）。"""
    rows = []
    ran = part["ran"].to_numpy()
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        mask = (value >= low) & (value < high) & ran
        if mask.sum() == 0:
            continue
        chosen = part[mask]
        rows.append([f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜", f"{int(mask.sum()):,}", common.pct(chosen["race_id"].nunique() / races),
                     common.pct((chosen[payout] > 0).mean()), common.pct(chosen[payout].sum() / (100 * len(chosen))), f"{chosen['win'].median():.1f}",
                     f"{np.exp(chosen['drift'].median()):.2f}"])
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    table = prepare(frame.deck(offset, "作る＋選ぶ"))
    out = [f"# 買う時刻（発走 {offset} 分前）の予想の当たり具合", "",
           "- mkt = 市場の材料だけ／abl = 能力の予想だけ（オッズなし）／full = 両方。「そのときの市場」は買う時刻の単勝オッズ、「確定の市場」は確定の単勝オッズ（買う時刻には見えない）。",
           "- 月 M のレースは M より前だけで学んだモデルで当てている。最後の評価の期間（2026-04〜）は含めていない。", ""]
    for period in ("作る", "選ぶ"):
        part = table[frame.period_mask(table["race_date"], period)]
        winners = part.groupby("race_id")["won"].transform("sum")
        clean = part[winners == 1].copy()
        clean["pw_final"] = clean["pw_final"].fillna(0.0)
        races = part["race_id"].nunique()
        out += [f"## {period}期間（{part['race_date'].min()}〜{part['race_date'].max()}・{races:,} レース）", "", "### 勝つ確率の当たり具合", "",
                common.table(HEAD, [quality_row(name, clean, column) for name, column in (("mkt", "pw_mkt"), ("abl", "pw_abl"), ("full", "pw_full"), ("そのときの市場", "pw_now"),
                                                                                           ("確定の市場", "pw_final"))]), ""]
        ran = part[part["ran"] & part["drift"].notna()]
        rows = [[kind, f"{np.abs(ran['drift'] - ran[f'drift_{kind}']).mean():.4f}", f"{np.abs(ran['drift']).mean():.4f}",
                 f"{np.corrcoef(ran['drift'], ran[f'drift_{kind}'])[0, 1]:.3f}"] for kind in KINDS]
        out += ["### 締め切りまでのオッズの動きの当たり具合", "", common.table(["予想", "外れの大きさ（平均）", "動かないと見たときの外れ", "相関"], rows), ""]
        for kind in ("mkt", "full"):
            now = part[f"pw_{kind}"].to_numpy() * part["win"].to_numpy()
            moved = now * np.exp(part[f"drift_{kind}"].to_numpy())
            head = ["期待値の帯", "頭数", "レースの割合", "的中率", "回収率", "そのときのオッズの中央", "確定÷そのとき の中央"]
            out += [f"### 単勝の期待値の帯ごとの回収率（{kind}）", "", "期待値 = 勝つ確率 × そのときの単勝オッズ", "", common.table(head, band_rows(part, now, "win_payout", races)), "",
                    "期待値 = 勝つ確率 × そのときの単勝オッズ × 予想したオッズの動き", "", common.table(head, band_rows(part, moved, "win_payout", races)), ""]
            place = part[f"pp_{kind}"].to_numpy() * part["plo"].fillna(0).to_numpy()
            place = np.where(part["m_field"] >= 5, place, 0.0)
            out += [f"### 複勝の期待値の帯ごとの回収率（{kind}）", "", "期待値 = 複勝圏に入る確率 × そのときの複勝オッズの下限", "",
                    common.table(head, band_rows(part, place, "place_payout", races)), ""]
        # 「確定のオッズが分かっていた場合」の上限は、ここでは出さない（買う時刻のオッズで学んだ確率に確定オッズを掛けても、上限にならない）。
        # 上限は a11（確定オッズを材料に入れて学んだ予想）の 05-…md を見る。
    (common.REPORTS / "04-買う時刻の予想の当たり具合.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
