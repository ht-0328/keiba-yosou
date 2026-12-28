"""回収率でなく確率の当たりで見た試し（続きの研究の 1・2 と、イの中央での確かめ）も、試した方式.csv に残す。

    python c20_log_tries.py          # c16・c17・c18 のあとに流す
"""

from __future__ import annotations

import pandas as pd

import g_common as g
from g_common import common

import c17_rough_jra as rough
from c16_signals import PERIODS, STAGES, gains, interval
from c18_jra_shift import place_gain, win_gain

SIDE = "続きの研究・確率の当たり"


def text(value: pd.Series) -> str:
    return "{:+.4f}（{:+.4f}〜{:+.4f}）".format(*interval(value))


def main() -> None:
    common.lower_priority()
    rows = []
    for moment in ("14", "12", "確定"):
        name = moment if moment == "確定" else f"K{moment}"
        joined, moved = [pd.read_parquet(g.DATA / f"{stem}-{moment}.parquet") for stem in ("signals", "jra-shift")]
        for period, first, end in PERIODS:
            part = joined[joined["date"].between(first, end, inclusive="left")]
            found = {f"売れ方を合わせる（{stage}）": gains(part, stage) for stage in STAGES}
            part = moved[moved["race_date"].between(first, end, inclusive="left")]
            found["中央から学んだずれを移す"] = (win_gain(part), place_gain(part))
            rows += [{"時刻": name, "予想": SIDE, "形": f"{title}・{period}", f"{period}レース": len(place), "ひとこと": f"対数尤度の差 勝ち馬 {text(win)}・3着以内 {text(place)}"} for title, (win, place) in found.items()]
    table = rough.rows()
    table = table[table["chance"] >= rough.LINE]
    for title, low, high in rough.BANDS:
        part = table[table["rank"].between(low, high)]
        rows.append({"時刻": "確定", "予想": SIDE, "形": f"中央のダートのオープン・重賞で見込み {rough.LINE} 以上・{title}の単勝", "ひとこと": f"{part['race_id'].nunique()} レース・回収率 {common.pct(part['paid'].mean() / 100)}（イの独立した確かめ）"})
    path = g.OUT / "試した方式.csv"
    old = pd.read_csv(path)
    pd.concat([old[old["予想"] != SIDE], pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows)[["時刻", "形", "ひとこと"]].to_string())


if __name__ == "__main__":
    main()
