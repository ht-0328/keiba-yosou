"""組の確率の作り方を変える: 馬ごとの「勝ち切る・2着に来る・3着に来る」の確率に合わせた表と、今の作り方（勝つ確率の比で割り振る）を比べる。

    uv run python "research/地方の予想の作り直し/analysis/a23_position_model.py" 12

- 今の作り方（combo.order_probabilities）: 2着・3着は、残りの馬の「勝つ確率の λ 乗」の割合。どの馬も、勝つ力と 2〜3 着に来る力の比が同じと置く。
- 新しい作り方（combo.position_tables）: 買う時刻の予想の 1着・2着以内・3着以内の確率から、馬ごとの「ちょうど2着」「ちょうど3着」の確率を出し、
  1着・2着・3着の合計がそれに合う表を作る（勝ち切れないが 2〜3 着には来る馬を、そのまま表せる）。
- 物差し: 実際の 1→2 着・1→2→3 着の並びに付けた確率の対数（高いほど良い）と、期待値の帯ごとの回収率（券種ごと）。
  期待値に使う払戻の見込みは、どちらも同じ（市場の見立てから作る a12 の式）。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/23-組の確率の作り方の比べ.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a12_candidates  # noqa: E402
import a15_rate_grid  # noqa: E402
import combo  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

TICKETS = ("馬連", "ワイド", "馬単", "3連複", "3連単")
BANDS = [(1.0, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, 99.0)]
FLOOR = 1e-4


def with_positions(table: pd.DataFrame, kind: str) -> pd.DataFrame:
    """馬ごとの「ちょうど2着」「ちょうど3着」の確率（レースの中の合計 1）を付ける。"""
    table = table.sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    win = frame.normalize_in_race(table, f"won_{kind}")
    top2 = frame.normalize_in_race(table, f"top2_{kind}", 2.0)
    top3 = frame.normalize_in_race(table, f"top3_{kind}", 3.0)
    for name, values in (("second", np.clip(top2 - win, FLOOR, None)), ("third", np.clip(top3 - top2, FLOOR, None))):
        series = pd.Series(values, index=table.index)
        table[name] = (series / series.groupby(table["race_id"]).transform("sum")).to_numpy()
    return table


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    saved = json.loads((common.DATA / f"combo-params-K{offset}-full.json").read_text(encoding="utf-8"))
    lambdas, payout_params = saved["lambdas"], saved["payout"]
    table = with_positions(frame.deck(offset, "作る＋選ぶ"), "full")
    positions = {race_id: (part["second"].to_numpy(), part["third"].to_numpy()) for race_id, part in table.groupby("race_id", sort=False)}
    races = a12_candidates.race_arrays(table, "full")
    scores = []          # (開催日, 馬単の対数・今, 馬単の対数・新, 3連単の対数・今, 3連単の対数・新)
    parts = []
    for race in races:
        n = len(race["no"])
        if n < 4:
            continue
        second, third = positions[race["race_id"]]
        old = combo.order_probabilities(race["pw"], *lambdas["model"])
        new = combo.position_tables(race["pw"], second, third)
        spots = a12_candidates.podium(race)
        if spots is not None:
            first, runner, show = spots
            scores.append((race["date"], np.log(max(old[0][first, runner], 1e-9)), np.log(max(new[0][first, runner], 1e-9)),
                           np.log(max(old[1][first, runner, show], 1e-9)), np.log(max(new[1][first, runner, show], 1e-9))))
        market = a12_candidates.tables(race["q"], race["frame"], *lambdas["market"])
        for method, (exacta, trifecta) in (("今の作り方", old), ("着順ごと", new)):
            model = a12_candidates.tables_from(race["pw"], exacta, trifecta, race["frame"])
            for ticket in TICKETS:
                combos = a12_candidates.combos_of(ticket, n, race["frame"])
                p = a12_candidates.lookup(model[ticket], combos)
                pay = np.maximum(a12_candidates.payout_hat(a12_candidates.lookup(market[ticket], combos), payout_params[ticket]), 100.0)
                ev = p * pay / 100.0
                keep = (ev >= 1.0) & (p >= a15_rate_grid.P_MIN[ticket])
                if not keep.any():
                    continue
                nos = a12_candidates.numbers(ticket, race, combos[keep])
                parts.append(pd.DataFrame({"race_id": race["race_id"], "race_date": race["date"], "method": method, "ticket": ticket, "a": nos[:, 0], "b": nos[:, 1],
                                           "c": nos[:, 2], "p": p[keep], "ev": ev[keep], "stake": 100.0}))
    score = pd.DataFrame(scores, columns=["race_date", "exacta_old", "exacta_new", "trifecta_old", "trifecta_new"])
    rows = []
    for period in ("作る", "選ぶ"):
        part = score[frame.period_mask(score["race_date"], period)]
        rows.append([period, f"{len(part):,}", f"{part['exacta_old'].mean():.4f}", f"{part['exacta_new'].mean():.4f}", f"{part['trifecta_old'].mean():.4f}", f"{part['trifecta_new'].mean():.4f}"])
    out = [f"# 組の確率の作り方の比べ（発走 {offset} 分前・予想 full）", "",
           "今の作り方 = 勝つ確率の比で 2・3 着を割り振る。着順ごと = 馬ごとの 1着・2着・3着の確率に合わせた表。最後の評価の期間は含めていない。", "",
           "## 実際の並びに付けた確率の対数（高いほど良い）", "",
           common.table(["期間", "レース", "1→2 着（今の作り方）", "1→2 着（着順ごと）", "1→2→3 着（今の作り方）", "1→2→3 着（着順ごと）"], rows), ""]
    cands = pd.concat(parts, ignore_index=True)
    pay, gone = frame.payouts(), frame.refunds(table)
    done = settle.settle(cands, pay, gone)
    for column in ("method", "ev", "race_date"):
        done[column] = cands[column].to_numpy()
    band_rows = []
    for ticket in TICKETS:
        for low, high in BANDS:
            for period in ("作る", "選ぶ"):
                cells = [ticket, f"{low:.1f}〜{high:.1f}" if high < 99 else f"{low:.1f}〜", period]
                for method in ("今の作り方", "着順ごと"):
                    part = done[(done["ticket"] == ticket) & (done["method"] == method) & (done["ev"] >= low) & (done["ev"] < high) & frame.period_mask(done["race_date"], period)]
                    bought = part[part["stake"] > 0]
                    cells += [f"{len(bought):,}", common.pct((bought["paid"] > 0).mean()) if len(bought) else "－",
                              common.pct(bought["paid"].sum() / bought["stake"].sum()) if len(bought) else "－",
                              common.pct(settle.without_top(bought, 5)) if len(bought) else "－"]
                band_rows.append(cells)
    out += ["## 期待値の帯ごとの回収率（期待値 1.0 以上の組を全部買ったとき）", "",
            common.table(["券種", "期待値の帯", "期間", "点数（今の作り方）", "的中率", "回収率", "上位5件を除く", "点数（着順ごと）", "的中率 ", "回収率 ", "上位5件を除く "], band_rows), ""]
    (common.REPORTS / "23-組の確率の作り方の比べ.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
