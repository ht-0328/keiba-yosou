"""オッズが無いときの代わりの予想（no_odds.py）を、全ファイナルに当てる（どのレースも「オッズが無い」としたときの成績を数えるため）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k15_no_odds.py"

出力は data/scores-代替.parquet（race_id・horse_no・s1・s2・s3・odds）。売れ方の見込みと確定の売れ方の近さも画面に出す。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import final_fit  # noqa: E402
import no_odds  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    data = final_fit.Data((14,))
    rows, parts = data.applied[14], []
    for start, end in zip(final_fit.STARTS[:-1], [*final_fit.STARTS[1:-1], "2099-01-01"]):
        now = rows[(rows["race_date"] >= start) & (rows["race_date"] < end)]
        parts.append(no_odds.scores(*no_odds.fit(data.learn, start), now))
        near = parts[-1].merge(now[["race_id", "horse_no", "lm"]], on=["race_id", "horse_no"])
        rank = near.groupby("race_id")[["odds", "lm"]].rank()
        print(start, f"売れ方との順位の相関 {-rank['odds'].corr(rank['lm']):.3f}", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(here.DATA / "scores-代替.parquet", index=False)


if __name__ == "__main__":
    main()
