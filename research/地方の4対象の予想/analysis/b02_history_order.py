"""過去の時系列オッズ（0B41 単複枠・0B42 馬連）を取る順の一覧を、4対象のレースから先に並べて作る。

    uv run python "research/地方の4対象の予想/analysis/b02_history_order.py" <出力のファイル>

順番: 交流重賞と高知ファイナル（2020年〜。どちらの種別も）→ 南関東の馬連 → ばんえいの馬連（作る・選ぶの期間）→ 南関東・ばんえいの 2022〜2023 年 → 最後の評価の期間の馬連。
キーは 開催日＋競馬場＋レース番号（12 桁）。もう手元に元ファイルがあるものは入れない。取った中身を見ることと、成績を数えることは別（最後の評価の期間は、取るだけで数えない）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import raw_odds  # noqa: E402

FIRST = "2020-01-01"
SMALL, LARGE = list(base.ALWAYS), [base.SOUTH, base.BANEI]


def blocks(races: pd.DataFrame, today: str) -> list[tuple[str, pd.DataFrame]]:
    past = races[(races["date"] >= FIRST) & (races["date"] < today)]
    small, development = past[past["target"].isin(SMALL)], past["date"].between("2024-01-01", "2026-03-31")
    early = past["date"].between("2022-01-01", "2023-12-31")
    out = [(spec, small[small["date"] < base.FINAL_FROM].sort_values("race_id", ascending=False)) for spec in ("0B41", "0B42")]
    out += [("0B42", past[development & (past["target"] == target)].sort_values("race_id", ascending=False)) for target in LARGE]
    out += [("0B42", past[past["target"].isin(SMALL + LARGE) & (past["date"] >= base.FINAL_FROM)])]
    out += [(spec, past[early & (past["target"] == target)].sort_values("race_id", ascending=False)) for spec in ("0B41", "0B42") for target in LARGE]
    return out


def lines(plan: list[tuple[str, pd.DataFrame]]) -> list[str]:
    out = []
    for spec, part in plan:
        keys = [key for key in (part["race_id"].str[:10] + part["race_id"].str[14:16]) if not (raw_odds.CACHE / key[:4] / f"{spec}{key}.rtd").exists()]
        print(f"{spec} {'・'.join(sorted(part['target'].unique()))} {part['date'].min()}〜{part['date'].max()}: {len(keys):,} / {len(part):,} レース")
        out += [f"{spec},{key}" for key in keys]
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    found = lines(blocks(pd.read_parquet(base.DATA / "races.parquet"), "2026-12-28"))
    Path(sys.argv[1]).write_text("\n".join(found) + "\n", encoding="ascii", newline="\n")
    print(f"合わせて {len(found):,} 件")
