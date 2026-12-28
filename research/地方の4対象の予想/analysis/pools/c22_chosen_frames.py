"""期待値の高い枠連・枠単だけを選んだときに、見積もりと実際の発走前のオッズが、確定オッズからどれだけずれるか（南関東）。c19 がためた分を使う。

    uv run python "research/地方の4対象の予想/analysis/pools/c22_chosen_frames.py"

- 組全体では正しい見積もりでも、期待値の高い組だけを選ぶと、選んだ組の見積もりは高すぎになる（高く間違えた組ほど選ばれ、予想が高く見る組は締め切りまでに売れるため）。その大きさを測る。
- 当たる確率: 南関東の担当が、もう見た期間のレースに付けた勝つ確率（south/data/seen/horses-K<分>.parquet の p_close）から、着順の表（pool_order）で作る。期待値 = 当たる確率 × 払戻の見込み（買う時刻の単勝・複勝・枠連から）。
- 選ぶ組: 当たる確率が LOWEST 以上で、期待値が線以上の組を、期待値の高い順に MOST 点まで。
- 「確定で数えた期待値」は 当たる確率 × 確定オッズ の平均。買う時刻には分からない値なので、組を選ぶのには使わない。
出力: 選んだ枠の組のずれ.md・.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import pool_order  # noqa: E402
from c19_live_vs_estimate import MINUTES, STORE, with_answers  # noqa: E402
from pool_final import FinalOdds  # noqa: E402
from pool_layout import SOLD  # noqa: E402
from pool_shelf import RecordShelf  # noqa: E402

NAME, SEEN = "選んだ枠の組のずれ", pool_paths.REPORT.parent / "south" / "data" / "seen"
#: 券種 → 当たる確率の下限（これより小さい組は、確率の誤差のほうが大きい）。
LOWEST = {"枠連": 0.01, "枠単": 0.005}
LINES, MOST = (0.0, 1.0, 1.2, 1.5), 5


def probabilities(minutes: int, race_ids: set[str]) -> pd.DataFrame:
    """枠連と枠単の、組ごとの当たる確率（race_id・minutes・ticket・a・b・c・p）。予想の欠けた馬がいるレースは入れない。"""
    horses = pd.read_parquet(SEEN / f"horses-K{minutes}.parquet", columns=["race_id", "horse_no", "frame_no", "p_close"])
    parts = []
    for race_id, part in horses[horses["race_id"].isin(race_ids)].groupby("race_id"):
        if (part["p_close"] > 0).all():
            numbers, frames = part["horse_no"].astype(int).tolist(), part["frame_no"].astype(int).tolist()
            parts.append(pool_order.ticket_probabilities(part["p_close"].tolist(), numbers, frames, base.SOUTH, sold=tuple(LOWEST)).assign(race_id=race_id, minutes=minutes))
    return pd.concat(parts, ignore_index=True).astype({"a": int, "b": int, "c": int})


def pick(table: pd.DataFrame, line: float) -> pd.DataFrame:
    """線を超えた組を、レースごとに期待値の高い順に MOST 点まで。線が 0 なら全部の組。"""
    good = table[table["ev"] >= line]
    return good.sort_values("ev", ascending=False, kind="stable").groupby("race_id").head(MOST) if line else good


def row_of(chosen: pd.DataFrame) -> dict:
    """選んだ組の、比のまん中と、期待値の平均。"""
    def middle(top: str, bottom: str) -> float:
        return float(np.exp(np.median(np.log(chosen[top] / chosen[bottom]))))

    hit = chosen[chosen["paid"] > 0]
    return {"レース": chosen["race_id"].nunique(), "点": len(chosen), "実際÷見積もり": middle("live", "hat"), "確定÷見積もり": middle("final", "hat"), "確定÷実際": middle("final", "live"),
            "見込みの期待値": chosen["ev"].mean(), "確定で数えた期待値": (chosen["p"] * chosen["final"]).mean(), "当たり": len(hit), "当たりの払戻÷払戻の見込み": (hit["paid"] / hit["payout_hat"]).mean()}


def main() -> None:
    common.lower_priority()
    wanted = [("target", "==", base.SOUTH), ("ticket", "in", list(LOWEST))]
    whole = pd.concat([pd.read_parquet(path, filters=wanted) for path in sorted(STORE.glob("*.parquet"))], ignore_index=True)
    table = with_answers(whole, FinalOdds(RecordShelf()))
    table = table[(table["state"] == SOLD) & table["final"].notna() & table["hat"].notna()]
    chance = pd.concat([probabilities(minutes, set(table["race_id"])) for minutes in MINUTES])
    table = table.merge(chance, on=["race_id", "minutes", "ticket", "a", "b", "c"])
    table = table[table["p"] >= table["ticket"].map(LOWEST)].assign(ev=lambda t: t["p"] * t["payout_hat"])
    rows = [{"分前": minutes, "券種": ticket, "期待値の線": line or "なし（全部の組）"} | row_of(chosen) for (minutes, ticket), part in table.groupby(["minutes", "ticket"], sort=False) for line in LINES if len(chosen := pick(part, line))]
    out = pd.DataFrame(rows)
    out.to_csv(pool_paths.REPORT / f"{NAME}.csv", index=False, encoding="utf-8-sig")
    text = f"# 期待値の高い枠の組だけを選んだときの、見積もりと実際のずれ（南関東）\n\n{table['date'].min()}〜{table['date'].max()}。比はまん中。買い方の成績ではなく、オッズの見積もりの答え合わせ。\n\n{out.to_markdown(index=False, floatfmt='.3f')}\n"
    (pool_paths.REPORT / f"{NAME}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
