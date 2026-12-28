"""南関東: 枠連の払戻の見込み（券種の部品 pool_payout）は、当たった組の全部では正しいか。買った組だけで高すぎるなら、期待値の高い順に選んだことの偏り。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s10_frame_payout.py" 14

当たりの払戻 ÷ 見込み を、期待値の帯・四半期ごとに出す（1 なら正しい）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import common  # noqa: E402
import pandas as pd  # noqa: E402
import s06_expected_vs_real as facts  # noqa: E402


def line(part: pd.DataFrame) -> str:
    won = part[part["back"] > 0]
    return f"組 {len(part):,}・当たり {len(won):,}／見込み {part['p'].sum():,.0f}・払戻÷見込み {won['back'].sum() / won['pay'].sum():.2f}・見込みの回収率 {part['ev'].mean():.2f} → 実際 {part['back'].mean():.1%}"


def main() -> None:
    common.lower_priority()
    table = facts.options(int(sys.argv[1]))
    table = table[table["ticket"] == "枠連"].assign(pay=lambda t: t["ev"] / t["p"])
    paid = pd.read_parquet(replay.base.DATA / "payouts.parquet", filters=[("ticket", "==", "枠連")])[[*replay.KEYS, "payout"]].astype({"a": int, "b": int})
    table = table.merge(paid, on=replay.KEYS, how="left").assign(back=lambda t: t["payout"].fillna(0.0) / 100.0)
    table = table[table["race_id"].isin(set(paid["race_id"]))]
    print("全部の組:", line(table))
    for name, part in table.groupby(pd.cut(table["ev"], [0, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 99], right=False), observed=True):
        print(f"期待値 {name}:", line(part))
    month = pd.PeriodIndex(pd.to_datetime(table["race_id"].str[:8]), freq="Q").astype(str)
    for name, part in table.groupby(month):
        print(f"{name} 全部の組: {line(part)}｜期待値 1.2 以上: {line(part[part['ev'] >= 1.2])}")


if __name__ == "__main__":
    main()
