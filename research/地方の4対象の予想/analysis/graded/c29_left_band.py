"""対象の外のレースで見つけた売れ残り（中央の馬の単勝 8〜60 倍）が、交流重賞でも売れ残っているかを確かめる。

    python c29_left_band.py

決まりは docs/交流重賞の重点改善-先に決めたこと.md（交流重賞で数える前に書いた）。出力は graded/28-中央の中穴の確かめ.md。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_common as g
import g_points as points
from c22_boards import PERIODS, Seen
from c26_exchange_check import rows as exchange_rows
from g_common import common

LOW, HIGH = 8.0, 60.0
BANDS = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 9999.0))


def gap(won: pd.Series, hoped: pd.Series) -> str:
    spread = np.sqrt((hoped * (1 - hoped)).sum())
    return f"{won.sum() / hoped.sum():.2f}（{(won.sum() - hoped.sum()) / spread:+.1f}）" if len(won) else "－"


def win_rows(seen: Seen) -> pd.DataFrame:
    """交流重賞の単勝: 1行 = 1頭（p = 見込み・price = 買う時刻の単勝・payout = 払戻・is_jra）。"""
    table = seen.board[(seen.board["ticket"] == "単勝") & (seen.board["stake"] > 0)]
    return table.merge(seen.horses[["race_id", "horse_no", "is_jra"]], left_on=["race_id", "a"], right_on=["race_id", "horse_no"])


def outside_rows() -> pd.DataFrame:
    """対象の外のレースを、同じ形の行にする（確定の単勝）。"""
    table = exchange_rows(fewest=1)
    return pd.DataFrame({"race_id": table["race_id"], "p": table["m"], "price": table["win_odds"], "payout": table["win_paid"], "is_jra": table["is_jra"], "period": "対象の外（確定）"})


def band_rows(table: pd.DataFrame, names: tuple[str, ...]) -> list[list[object]]:
    rows = []
    for jra, side in ((True, "中央"), (False, "地方")):
        for low, high in BANDS:
            part = table[(table["is_jra"] == jra) & (table["price"] >= low) & (table["price"] < high)]
            cells = []
            for name in names:
                some = part[part["period"] == name]
                cells.append("－" if not len(some) else f"{some['payout'].mean():.0f}%・{gap(some['payout'] > 0, some['p'])}・{len(some)}")
            both = part[part["period"].isin(PERIODS)]
            rows.append([side, f"{low:.0f}〜{high:.0f}倍" if high < 9999 else f"{low:.0f}倍〜", *cells, "－" if not len(both) else f"{both['payout'].mean():.0f}%・{gap(both['payout'] > 0, both['p'])}"])
    return rows


def picks(seen: Seen) -> dict[str, pd.DataFrame]:
    """形 C（帯の中央の馬を全部）と C1（そのうちいちばん売れている1頭）。"""
    table = win_rows(seen)
    band = table[table["is_jra"].astype(bool) & table["price"].between(LOW, HIGH)]
    return {"形 C: 帯の中央の馬の単勝を全部": band, "形 C1: そのうち1頭だけ": band.sort_values(["race_id", "price", "a"]).drop_duplicates("race_id")}


def main() -> None:
    common.lower_priority()
    lines = ["# 中央の中穴（単勝 8〜60 倍）は、交流重賞でも売れ残っているか", "", "- 対象の外のレース（条件交流・準重賞・特別、2016〜2026 年）で見つけた帯を、交流重賞にそのまま当てた。欄は 単勝の回収率・実際の勝ち数 ÷ 見込み（差は標準誤差の何倍か）・頭数。", ""]
    for moment in ("14", "12"):
        seen = Seen.read(moment)
        table, now = win_rows(seen), points.current(seen, moment)
        band = table[table["is_jra"].astype(bool) & table["price"].between(LOW, HIGH)]
        lines += [f"## 発走 {moment} 分前（「前」は確定の単勝）", "", common.table(["馬", "単勝", "対象の外（確定）", *PERIODS, "交流重賞の合計"], band_rows(pd.concat([table, outside_rows()], ignore_index=True), ("対象の外（確定）", *PERIODS))), "",
                  f"- 帯の中央の馬（交流重賞の4つの期間の合計）: 実際 ÷ 見込み {gap(band['payout'] > 0, band['p'])}・単勝の回収率 {band['payout'].mean():.1f}%。", ""]
        rows = []
        for name, bets in picks(seen).items():
            found = points.periods(bets, seen, now)
            rows.append([name, *[f"{common.pct(found[period]['的中率'], 0)}・{found[period]['点数']:.1f}点・{points.cell(found[period])}" for period in PERIODS]])
        lines += [common.table(["形（全レースで買う。帯の馬がいないレースは複勝1点）", *PERIODS], rows), ""]
    g.write(g.OUT / "28-中央の中穴の確かめ.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
