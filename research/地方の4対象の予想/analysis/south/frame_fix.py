"""枠連の見積もりの直し: 決めた方式の「払戻の見込み」は、期待値の高い組ほど高すぎる。もう当たり外れの分かっているレースだけで、当たる確率と払戻の見込みを直す部品。

    python frame_fix.py 14 12          # もう見た期間の全部で係数を決めて保存する（並行記録の案が使う。1回だけ。もうあれば止まる）

- なぜ高すぎるか: 見込みの式（pool_payout.py）は、買う時刻のオッズだけから作っていて、自分の予想を知らない。予想が高く見る組は、締め切りまでにほかの人にも買われてオッズが下がるので、期待値の高い組だけを選ぶと、選んだ組の見込みはいつも高すぎる。
- 払戻の直し: log(実際の払戻 ÷ 見込み) = 定数 ＋ a×log(期待値) ＋ b×log(見込み)。当たった組だけで決める。買う時刻の枠連のオッズを材料に足しても、合い方はほとんど変わらない（残りの広がり 0.245 → 0.244）ので入れない。
- 確率の直し: logit(当たる確率) = 定数 ＋ a×logit(予想の確率) ＋ b×logit(0.75 ÷ 見込み)。全部の組で決める。
- 過去の期間の成績を数えるときの係数は、その日を含まない側だけで決める（「作る」の中は半年を入れ替え、「選ぶ」には「作る」、「最後」には「作る」と「選ぶ」）。
- 並行記録（2026-12-28 から）に使う係数は、もう見た3期間の全部で決めて south/data/ に保存し、そのあとは変えない。
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import setup

import base
import luck_free
import pair_value

TICKET = "枠連"
EDGES = (pair_value.SPLIT, "2025-07-01", "2026-04-01")          # 作るの半分・選ぶの初日・最後の初日
#: 保存した係数。並行記録では base.REPORTS が作業フォルダに変わるので、研究の置き場を名指しで読む。
SAVED = base.PROJECT / "reports" / "地方の4対象の予想" / "south" / "data" / "枠連の見積もりの直し.json"


@dataclass(frozen=True)
class Fix:
    """直しの係数。"""

    pay: tuple[float, ...]           # 定数・log(期待値)・log(見込み)
    spread: float                    # 残りの広がりの半分（平均の値にするための足し）
    view: tuple[float, ...]          # 定数・予想の確率・見込みから読む確率


def pay_material(rows: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(rows)), np.log(rows["ev"].to_numpy(float)), np.log(rows["pay"].to_numpy(float))])


def view_material(rows: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(rows)), luck_free.logit(rows["p"].to_numpy(float)), luck_free.logit(np.minimum(0.75 / rows["pay"].to_numpy(float), 0.99))])


def learn(rows: pd.DataFrame) -> Fix:
    """``rows`` は枠連の候補（p・ev・pay・won・back）。"""
    hit = rows[rows["won"] > 0]
    x, y = pay_material(hit), np.log(hit["back"].to_numpy(float) / hit["pay"].to_numpy(float))
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    view = luck_free.fit(view_material(rows), rows["won"].to_numpy(float))
    return Fix(tuple(weights.tolist()), float(0.5 * (y - x @ weights).var()), tuple(view.tolist()))


def apply(rows: pd.DataFrame, fix: Fix, view: bool = True) -> pd.DataFrame:
    """直した払戻の見込みと期待値（``view`` なら当たる確率も直す）。元の値は p0・pay0・ev0 に残す。"""
    pay = rows["pay"].to_numpy(float) * np.exp(pay_material(rows) @ np.array(fix.pay) + fix.spread)
    p = 1 / (1 + np.exp(-(view_material(rows) @ np.array(fix.view)))) if view else rows["p"].to_numpy(float)
    return rows.assign(p0=rows["p"], pay0=rows["pay"], ev0=rows["ev"], p=p, pay=pay, ev=p * pay)


def folds(date: pd.Series) -> list[tuple[pd.Series, pd.Series]]:
    """（当てる行, 学ぶ行）の組。"""
    half, choose, last = EDGES
    first, second = date < half, (date >= half) & (date < choose)
    third, fourth = (date >= choose) & (date < last), date >= last
    return [(first, second), (second, first), (third, first | second), (fourth, first | second | third)]


def walk(table: pd.DataFrame, view: bool = True) -> pd.DataFrame:
    """候補の表の枠連だけを直す（単勝はそのまま）。"""
    frames, others = table[table["ticket"] == TICKET], table[table["ticket"] != TICKET]
    parts = [apply(frames[use], learn(frames[from_ & ~frames["refunded"]]), view) for use, from_ in folds(frames["date"])]
    return pd.concat([others, *parts], ignore_index=True)


def read(offset: int) -> Fix:
    """保存した係数（買う時刻ごと）。"""
    found = json.loads(SAVED.read_text(encoding="utf-8"))[f"K{offset}"]
    return Fix(tuple(found["pay"]), found["spread"], tuple(found["view"]))


def main() -> None:
    import outcomes          # 並行記録では使わない重い部品なので、ここだけで読み込む

    if SAVED.exists():
        raise SystemExit(f"もう保存してあります（並行記録の案の動きが変わるので、上書きしません）: {SAVED}")
    found = {}
    for offset in [int(word) for word in sys.argv[1:]]:
        table = outcomes.table(offset)
        rows = table[(table["ticket"] == TICKET) & ~table["refunded"]]
        found[f"K{offset}"] = asdict(learn(rows)) | {"学んだ期間": f"{rows['date'].min()}〜{rows['date'].max()}", "当たった組": int(rows["won"].sum()), "組": len(rows)}
    SAVED.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(found, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
