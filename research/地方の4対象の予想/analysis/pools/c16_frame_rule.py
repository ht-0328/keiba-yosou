"""同じ決着を枠で買うか馬番で買うかの決まりを、買う時刻に見えるものだけで比べる。

    uv run python "research/地方の4対象の予想/analysis/pools/c16_frame_rule.py"

- c06 の帯は確定の馬番のオッズで切っている。馬番のオッズがたまたま低く終わった組が安い帯に集まるので、枠が実際より良く見える。ここでは帯も選び方も 14 分前の見込み（odds_hat）だけで決める。
- 選び方: いつも馬番／いつも枠／見込みの高いほう／見込みの合成オッズが線より安ければ枠・高ければ馬番（線 10・30・100 倍）。
- 差は2通り。①実際の回収率の差（レースごとに対にした標準誤差つき）。②確定の倍率の差: 組の重みを見込みのオッズの逆数にして、枠と馬番の確定オッズの重みつき合計を比べる（当たり外れの運が入らず、どちらの確定オッズにも寄らない）。
出力: 枠の選び方.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c06_frames as frames  # noqa: E402
import common  # noqa: E402

LINES = (10, 30, 100)


def rules(part: pd.DataFrame, middle: np.ndarray) -> dict[str, np.ndarray]:
    """決まりの名前 → 枠を買う組か。"""
    out = {"いつも枠": np.ones(len(part), dtype=bool), "見込みの高いほう": (part["odds_hat_frame"] > part["odds_hat_horse"]).to_numpy()}
    return out | {f"見込みが{line}倍未満なら枠・以上なら馬番": middle < line for line in LINES}


def row_of(part: pd.DataFrame, middle: np.ndarray, take: np.ndarray) -> dict[str, float]:
    by_horse, by_frame = np.where(part["hit"] > 0, part["odds_horse"], 0.0), np.where(part["payout"] > 0, part["odds_frame"], 0.0)
    gap = np.where(take, by_frame - by_horse, 0.0)
    race = pd.Series(gap).groupby(part["race_id"].to_numpy()).sum()
    weight = 1.0 / middle
    chosen = np.where(take, part["odds_frame"], part["odds_horse"])
    return {"組の数": len(part), "当たり": int((part["hit"] > 0).sum()), "枠を買う割合": take.mean(), "回収率・馬番": by_horse.mean(), "回収率・決まり": np.where(take, by_frame, by_horse).mean(), "回収率の差": gap.mean(),
            "差の標準誤差": np.sqrt((race ** 2).sum()) / len(part), "確定の倍率（決まり÷馬番）": (weight * chosen).sum() / (weight * part["odds_horse"]).sum()}


def main() -> None:
    common.lower_priority()
    rows = []
    for target in base.TARGETS:
        for ticket in frames.PAIRS:
            if ticket == "枠単" and target not in (base.GRADED, base.SOUTH):
                continue
            table = frames.paired(target, ticket)
            table = table[np.isfinite(table["odds_hat_frame"]) & np.isfinite(table["odds_hat_horse"])]
            middle = np.sqrt(table["odds_hat_frame"] * table["odds_hat_horse"]).to_numpy()
            for period in ("作る", "選ぶ"):
                for kind in ("全部", "1頭どうし", "2頭以上の枠を含む", "ゾロ目"):
                    for name, inside in {"全部": middle > 0, "30倍未満": middle < 30, "30〜100倍": (middle >= 30) & (middle < 100), "100倍以上": middle >= 100}.items():
                        keep = (table["period"] == period).to_numpy() & ((kind == "全部") | (table["kind"] == kind).to_numpy()) & inside
                        if keep.sum() < 100:
                            continue
                        part = table[keep]
                        rows += [{"対象": target, "枠": ticket, "期間": period, "組の形": kind, "見込みの帯": name, "決まり": rule, **row_of(part, middle[keep], take)} for rule, take in rules(part, middle[keep]).items()]
    pd.DataFrame(rows).to_csv(pool_paths.REPORT / "枠の選び方.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
