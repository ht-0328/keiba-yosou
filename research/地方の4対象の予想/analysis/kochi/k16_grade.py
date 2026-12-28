"""推奨度と、荒れやすさで形を変える案の下調べ: 買う時刻に分かる値で3つに分けたとき、成績が本当に違うか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k16_grade.py" 本命 14

- 区切りは「作る」の全レースの3等分点で決め、「選ぶ」にはその値をそのまま当てる。
- 形は strategy.py の予算 3,000 円・1,000 円と、堅いとき向けの形（3連複・ワイド中心）・荒れるとき向けの形（割安な馬の1着だけ）。
出力は kochi/16-推奨度の下調べ.md と data/grade-<予想>-K<K>.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import forms  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import quick  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402
from strategy import PLANS, Plan  # noqa: E402


def only_first(view, who: str):
    """荒れるとき向け・堅いとき向けの3連単（1着を割安な馬か1番人気に固定した半分だけ）。"""
    bets, favorite, cheap, others = strategy.bets_of(view, PLANS[3000])
    head = int(view.numbers[cheap if who == "割安" else favorite])
    return [bet for bet in bets if bet[0] == "3連単" and bet[1] == head]


FORMS = {"3,000円の形": lambda v: strategy.bets_of(v, PLANS[3000])[0], "1,000円の形": lambda v: strategy.bets_of(v, PLANS[1000])[0], "割安な馬の1着だけ": lambda v: only_first(v, "割安"), "1番人気の1着だけ": lambda v: only_first(v, "1番人気"),
         "3連複とワイド": lambda v: strategy.bets_of(v, Plan(partners=6, trifecta=1, trio=200, wide=1000))[0][1:]}


def facts(view) -> dict[str, float]:
    bets, favorite, cheap, _ = strategy.bets_of(view, PLANS[3000])
    order = view.chance("3連単")
    price = np.where(order > 0, view.price("3連単"), 1.0)
    at = {int(number): index for index, number in enumerate(view.numbers)}
    back = sum(yen * view.chance(ticket)[tuple(at[n] for n in (a, b, c) if n)] * view.price(ticket)[tuple(at[n] for n in (a, b, c) if n)] for ticket, a, b, c, yen in bets)
    hit = sum(view.chance("3連単")[tuple(at[n] for n in bet[1:4])] for bet in bets if bet[0] == "3連単")
    top = np.sort(view.share)[::-1]
    return {"買い目の期待値": back / sum(bet[4] for bet in bets), "◎−○の期待値": strategy.pair_value(view, cheap, favorite), "◎の割安さ": view.value[cheap], "○の割安さ": view.value[favorite], "3連単の当たる確率": hit,
            "◎の勝つ確率": view.p1[cheap], "○の勝つ確率": view.p1[favorite], "上位3頭の売れ方": top[:3].sum(), "散らばり": view.facts["entropy"], "見込みの払戻": float((order * np.log(np.clip(price, 1.0, None))).sum()),
            "頭数": len(view.numbers), "距離": view.facts["distance_m"], "◎の人気": view.rank[cheap]}


def main() -> None:
    model, minutes = sys.argv[1], int(sys.argv[2])
    lab = setup_race.Lab(minutes)
    views = lab.views(model)
    known = pd.DataFrame([{"race_id": view.race_id, **facts(view)} for view in views]).set_index("race_id")
    rows = []
    for form, make in FORMS.items():
        table = lab.run(views, make).join(known, rsuffix="_f")
        for name in known:
            edges = np.quantile(table.loc[table["period"] == "作る", name], [1 / 3, 2 / 3])
            level = np.digitize(table[name], edges)
            for (part, at), found in table.groupby(["part", level]):
                rows.append({"予想": model, "券種": "混ぜる", "形": f"{form}|{name}|{'低中高'[at]}", "期間": part, **quick.score(found)})
    out = pd.DataFrame(rows)
    out.to_csv(here.DATA / f"grade-{model}-K{minutes}.csv", index=False, encoding="utf-8")
    text = [f"# 推奨度と形の変え方の下調べ（発走 {minutes} 分前・予想は {model}）", "", "買う時刻に分かる値で3等分（区切りは「作る」で決めて「選ぶ」にそのまま当てる）。回収率（的中率）。", ""]
    for form in FORMS:
        part = out[out["形"].str.startswith(form + "|")]
        cells = {(row.形.split("|")[1], row.形.split("|")[2], row.期間): f"{common.pct(row.回収率, 0)}（{common.pct(row.的中率, 0)}）" for row in part.itertuples()}
        text += [f"## {form}", "", common.table(["値", *[f"{part} {level}" for part in setup_race.PARTS for level in "低中高"]], [[name, *[cells.get((name, level, part), "－") for part in setup_race.PARTS for level in "低中高"]] for name in known]), ""]
    (here.OUT / "16-推奨度の下調べ.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
