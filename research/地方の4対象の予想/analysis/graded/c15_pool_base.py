"""市場だけの形の基準を、共通の着順の部品（pools/pool_order.order）で数え直し、選んだ形・専用を足した形と並べる。

    python c15_pool_base.py          # c11_forms.py のあとに流す（試した方式.csv に、この基準の行と、c12_place.py の行を足す）

勝つ確率は、その時刻の単勝の逆数の割合。違うのは 2着・3着への割り振りだけ（共通の部品は、馬番の近い馬どうしの上乗せも入る）。
共通の部品の指数は 2016 年〜2024-06 の着順で決めたものなので、「作る」は答えを見た分だけ甘い。「選ぶ」には関係しない。
出力は graded/12-共通の部品での基準.md と 試した方式.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import g_common as g
from g_common import base, common

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pools"))

import pool_order  # noqa: E402
from c09_catalog import catalog, measure, settled_board  # noqa: E402
from c11_forms import forms  # noqa: E402

KEYS = ["race_id", "ticket", "a", "b", "c"]
SIDE = "市場だけ（共通の部品）"
NOTES = {"確定": "参考（買う時刻には見えないオッズ）", "14": "主", "12": "8分前に始める場合"}
CHOSEN = "複勝1（期待値・確率50%以上）"


def with_pool_order(moment: str, done: pd.DataFrame) -> pd.DataFrame:
    """精算済みの盤の、市場だけの確率（pm・ev_market）を、共通の部品のものに差し替える。"""
    horses = pd.read_parquet(g.DATA / f"horses-{moment}.parquet", columns=["race_id", "horse_no", "frame", "win"])
    parts = []
    for race, rows in horses[horses["win"] > 0].sort_values(["race_id", "horse_no"]).groupby("race_id"):
        table = pool_order.ticket_probabilities((1 / rows["win"]).to_numpy(), rows["horse_no"].astype(int).to_numpy(), rows["frame"].astype(int).to_numpy(), base.GRADED)
        parts.append(table.assign(race_id=race))
    found = done.drop(columns=["pm", "ev_market"]).merge(pd.concat(parts, ignore_index=True).rename(columns={"p": "pm"}), on=KEYS, how="left")
    if len(found) != len(done) or found["pm"].isna().any():
        raise ValueError(f"{moment}: 組が合わない（{len(done)} → {len(found)}・確率なし {int(found['pm'].isna().sum())}）")
    found["ev_market"] = found["pm"] * found["price"]
    return found


def same_picks(own: pd.DataFrame, other: pd.DataFrame) -> float:
    """選んだ形で、同じ馬を買うレースの割合。"""
    pair = own[["race_id", "a"]].merge(other[["race_id", "a"]], on="race_id", suffixes=("", "_other"))
    return float((pair["a"] == pair["a_other"]).mean())


def main() -> None:
    common.lower_priority()
    rows, catalogs, notes = [], [], []
    for moment, note in NOTES.items():
        name = moment if moment == "確定" else f"K{moment}"
        done = settled_board(moment)
        pooled = with_pool_order(moment, done)
        own, other = forms(done, "市場だけ"), forms(pooled, "市場だけ")
        extra = {"時刻": name, "ひとこと": note}
        rows += [{**extra, "予想": SIDE, **measure(form, bets)} for form, bets in other.items()]
        found = catalog(pooled)
        catalogs.append(found[found["形"].str.contains("市場だけ")].assign(予想=f"一覧・{SIDE}", **extra))
        notes.append(f"- {name}: 選んだ形で同じ馬を買うレースは {common.pct(same_picks(own[CHOSEN], other[CHOSEN]))}。")
    fresh = pd.DataFrame(rows)
    path = g.OUT / "試した方式.csv"
    old = pd.read_csv(path)
    old = old[~old["予想"].str.contains("共通の部品|複勝の当て直し")]
    place = pd.read_csv(g.DATA / "place-tries.csv")          # c12_place.py が試した形も、同じ一覧に残す
    place["時刻"] = place["時刻"].astype(str).map(lambda name: name if name == "確定" else f"K{name.lstrip('K')}")
    place["ひとこと"] = place["時刻"].str.lstrip("K").map(NOTES)
    pd.concat([old, fresh, *catalogs, place], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
    whole = pd.concat([old[old["予想"].isin(["市場だけ", "専用を足す"])], fresh]).set_index(["形", "時刻", "予想"])

    def cell(form: str, name: str, side: str, period: str) -> str:
        line = whole.loc[(form, name, side)]
        return f"{common.pct(line[period + '回収'])}（{line[period + '下'] * 100:.0f}〜{line[period + '上'] * 100:.0f}）"

    columns = [(name, side, period) for name in ("K14",) for period in ("作る", "選ぶ") for side in (SIDE, "市場だけ", "専用を足す")]
    order = whole.xs("K14", level="時刻").xs(SIDE, level="予想").sort_values("作る下", ascending=False).index
    table = common.table(["形", *[f"{period} {side}" for _, side, period in columns]], [[form, *[cell(form, *column[:2], column[2]) for column in columns]] for form in order])
    chosen = [[name, *[cell(CHOSEN, name, side, period) for period in ("作る", "選ぶ") for side in (SIDE, "市場だけ")]] for name in ("K14", "K12", "確定")]
    beaten = [form for form in order if all(whole.loc[(form, "K14", "専用を足す")][f"{period}回収"] > whole.loc[(form, "K14", SIDE)][f"{period}回収"] for period in ("作る", "選ぶ"))]
    lines = ["# 市場だけの形の基準（共通の着順の部品で数え直し）", "", *notes, f"- 専用を足した形が、作る・選ぶの両方で基準を上回った形: {'、'.join(beaten) if beaten else 'なし'}", "",
             f"## 選んだ形（{CHOSEN}）", "", common.table(["時刻", "作る 共通の部品", "作る 自分の部品", "選ぶ 共通の部品", "選ぶ 自分の部品"], chosen), "", "## 14分前の全部の形", "", table]
    g.write(g.OUT / "12-共通の部品での基準.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
