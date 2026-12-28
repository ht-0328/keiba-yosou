"""重点改善で試した形を全部、試した方式.csv に足す（前からの行は変えない。何度流しても同じ）。

    python c36_log_improve.py          # c24・c25・c27 を 14 と 12 で、c28〜c30 を流したあと

別のレース（条件交流など）での確かめは、27 の表の行を「ひとこと」に写す。
"""

from __future__ import annotations

import re

import pandas as pd

import c29_left_band as left
import c30_causes as causes
import g_common as g
import g_points as points
from c22_boards import PERIODS, Seen
from g_common import common

SIDE = "重点改善"
NAMES = {"レース": "レース", "点数": "点数", "的中率": "的中", "回収率": "回収", "下": "下", "上": "上", "上位5件除き": "上位5除く"}
OUTSIDE = g.OUT / "27-有望な形の確かめ-条件交流.md"


def wide(table: pd.DataFrame, moment: str, side: str) -> pd.DataFrame:
    """形ごとの4つの期間の成績（1行 = 形・期間）を、記録の1行 = 形 に直す。"""
    parts = [table[table["期間"] == period].set_index("形")[list(NAMES)].rename(columns={name: f"{period}{short}" for name, short in NAMES.items()}) for period in PERIODS]
    return pd.concat(parts, axis=1).reset_index().assign(時刻=f"K{moment}", 予想=f"{SIDE}・{side}", ひとこと="前は確定の単勝で選んだ参考")


def saved(moment: str) -> list[pd.DataFrame]:
    out = []
    for name, side in (("points", "売れ方だけの確率"), ("typed-points", "型を入れた確率")):
        table = pd.read_csv(g.DATA / f"{name}-{moment}.csv")
        out.append(wide(table.assign(形=table["券種"] + "・" + table["並べ方"] + "・" + table["買う点数"].astype(str) + "点"), moment, side))
    return [*out, wide(pd.read_csv(g.DATA / f"shapes-{moment}.csv"), moment, "型に合わせた形")]


def counted(moment: str) -> pd.DataFrame:
    """29 と 28 で数えた形（低い配当を避ける・中央の中穴）。"""
    seen = Seen.read(moment)
    now, rows = points.current(seen, moment), []
    for side, shapes in (("低い配当の複勝を避ける", causes.floor_shapes(seen.board)), ("中央の中穴", left.picks(seen))):
        rows += [{"側": side, "形": name, "期間": period, **value} for name, bets in shapes.items() for period, value in points.periods(bets, seen, now).items()]
    table = pd.DataFrame(rows)
    return pd.concat([wide(part, moment, str(side)) for side, part in table.groupby("側", sort=False)], ignore_index=True)


def outside() -> pd.DataFrame:
    """別のレースでの確かめ（27 の表）。"""
    rows, moment = [], ""
    for line in OUTSIDE.read_text(encoding="utf-8").splitlines():
        found = re.match(r"## 発走 (\d+) 分前", line)
        moment = found.group(1) if found else moment
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if moment and len(cells) > 5 and cells[1].isdigit():
            rows.append({"時刻": f"K{moment}", "予想": f"{SIDE}・別のレースでの確かめ", "形": cells[0], "ひとこと": f"条件交流・準重賞・特別 {cells[1]} レース・的中 {cells[4]}・回収率 {cells[5]}"})
    return pd.DataFrame(rows)


def main() -> None:
    common.lower_priority()
    new = pd.concat([part for moment in ("14", "12") for part in (*saved(moment), counted(moment))] + [outside()], ignore_index=True)
    path = g.OUT / "試した方式.csv"
    old = pd.read_csv(path)
    kept = old[~old["予想"].astype(str).str.startswith(SIDE)]
    extra = [f"{period}{short}" for period in ("前", "最後") for short in NAMES.values()]
    columns = [name for name in kept.columns if name not in extra]
    whole = pd.concat([kept, new], ignore_index=True)[[*columns[:-1], *extra, columns[-1]]]          # 「ひとこと」はいつも最後の列
    whole.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"前からの行 {len(kept):,}・足した行 {len(new):,}")
    print(new.groupby(["予想", "時刻"]).size().to_string())


if __name__ == "__main__":
    main()
