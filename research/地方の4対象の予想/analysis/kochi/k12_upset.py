"""堅く決まるレースと荒れるレースの見分け（買う時刻に分かることだけ）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k12_upset.py" 14 本命

- 答え: 3連単の払戻が 300 倍未満（堅い）／1,000 倍以上（荒れ）／1番人気が3着以内。
- 1つずつの材料: 売れ方の散らばり・1番人気の売れ方・頭数・距離・逃げ先行の頭数・当日のそれまでの荒れ方・予想の1位の確率・予想から見た3連単の払戻の見込み など。
- 見分けの力は AUC（0.5 = 見分けられない、1 = 完全）。作る期間で向きを決め、選ぶ期間で同じ向きかを見る。
- まとめた見分け（ロジット）は、その年より前のレースだけで学ぶ。
出力は kochi/12-堅い荒れるの見分け.md と data/upset-K<K>.parquet（race_id・見込みの対数払戻・材料）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import setup_race  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

FEATURES = {"散らばり": "売れ方の散らばり（大きいほど混戦）", "1番人気": "1番人気の売れ方", "上位3頭": "上位3頭の売れ方の合計", "頭数": "頭数", "距離": "距離", "先行の頭数": "近走で前に行った馬の頭数", "逃げの頭数": "近走で逃げた馬の頭数",
            "近走の良さ": "出走馬の近走の3着以内率の平均", "当日の荒れ": "当日、それまでに3着以内に来た馬の人気の平均", "当日の1番人気": "当日、それまでの1番人気の勝率", "予想1位": "予想の1位の勝つ確率", "1番人気の割安": "1番人気の、予想 ÷ 売れ方",
            "見込みの払戻": "予想から見た3連単の払戻（対数の平均）"}


def race_rows(lab: setup_race.Lab, model: str) -> pd.DataFrame:
    rows = []
    for view in lab.views(model):
        facts, order = view.facts, view.chance("3連単")
        price = np.where(order > 0, view.price("3連単"), 1.0)
        top = np.sort(view.share)[::-1]
        rows.append({"race_id": view.race_id, "散らばり": facts["entropy"], "1番人気": top[0], "上位3頭": top[:3].sum(), "頭数": len(view.numbers), "距離": facts["distance_m"], "先行の頭数": facts["s_front3"],
                     "逃げの頭数": facts["s_led5"], "近走の良さ": facts["s_placed_mean"], "当日の荒れ": facts["day_pop"], "当日の1番人気": facts["day_fav_win"], "予想1位": view.p1.max(),
                     "1番人気の割安": view.value[view.favorite], "見込みの払戻": float((order * np.log(np.clip(price, 1.0, None))).sum()), "favorite": int(view.numbers[view.favorite])})
    table = pd.DataFrame(rows).set_index("race_id").join(lab.races)
    hits = {key[0]: (key[2:], value) for key, value in lab.fast.paid.items() if key[1] == "3連単"}
    table["payout"] = [hits.get(race, ((0, 0, 0), np.nan))[1] for race in table.index]
    table["fav_in"] = [favorite in hits.get(race, ((0, 0, 0), 0))[0] for race, favorite in table["favorite"].items()]
    return table[table["payout"].notna()].assign(part=lambda t: setup_race.part_of(t))


def auc(score: pd.Series, label: pd.Series) -> float:
    good = score.notna()
    rank, label = score[good].rank().to_numpy(), label[good].to_numpy()
    ones = label.sum()
    return float((rank[label].sum() - ones * (ones + 1) / 2) / (ones * (len(label) - ones))) if 0 < ones < len(label) else float("nan")


def walked(table: pd.DataFrame, label: pd.Series, names: list[str]) -> pd.Series:
    """その年より前だけで学んだロジット（縮めつき）の見込み。2020〜2021 年は学ぶだけ。"""
    out = pd.Series(np.nan, index=table.index)
    x = table[names].fillna(table[names].median())
    x = (x - x.mean()) / x.std()          # そろえるのは入力の目盛りだけ（答えは使わない）
    data = np.column_stack([np.ones(len(x)), x.to_numpy()])
    for year in range(2022, 2027):
        past, now = (table["date"] < f"{year}-01-01").to_numpy(), (table["date"].str[:4] == str(year)).to_numpy()
        y = label[past].to_numpy(dtype=float)

        def loss(beta: np.ndarray) -> float:
            score = data[past] @ beta
            return float((np.logaddexp(0, score) - y * score).sum() + 10.0 * (beta[1:] ** 2).sum())

        out[now] = data[now] @ minimize(loss, np.zeros(data.shape[1]), method="BFGS").x
    return out


def main() -> None:
    common.lower_priority()
    lab, model = setup_race.Lab(int(sys.argv[1])), sys.argv[2]
    table = race_rows(lab, model)
    table.to_parquet(here.DATA / f"upset-K{lab.minutes}.parquet")
    labels = {"堅い（300倍未満）": table["payout"] < 30000, "荒れ（1,000倍以上）": table["payout"] >= 100000, "1番人気が3着以内": table["fav_in"]}
    make = table["period"] == "作る"
    rows = [[name, FEATURES[name], *[f"{auc(table.loc[mask, name], label[mask]):.3f}" for label in labels.values() for mask in (make, ~make)]] for name in FEATURES]
    names = [name for name in FEATURES if name not in ("1番人気の割安",)]
    fitted = {title: walked(table, label, names) for title, label in labels.items()}
    rows.append(["まとめた見分け", "その年より前だけで学ぶ（作るは 2022 年〜）", *[f"{auc(fitted[title][mask], label[mask]):.3f}" for title, label in labels.items() for mask in (make, ~make)]])
    share = [[part, len(table[table["part"] == part]), *[common.pct(label[table["part"] == part].mean()) for label in labels.values()], f"{table.loc[table['part'] == part, 'payout'].median():,.0f}円"] for part in setup_race.PARTS]
    third = pd.qcut(table["見込みの払戻"], 3, labels=["堅め", "ふつう", "荒れ気味"])
    split = [[level, "作る" if is_make else "選ぶ", len(part), *[common.pct(labels[title][part.index].mean()) for title in labels], f"{part['payout'].median():,.0f}円"] for (level, is_make), part in table.groupby([third, make], observed=True)]
    head = [f"{title} {period}" for title in labels for period in ("作る", "選ぶ")]
    text = [f"# 堅く決まるレースと荒れるレースの見分け（発走 {lab.minutes} 分前・予想は {model}）", "", "## もとの割合", "", common.table(["期間", "レース", *labels, "3連単の払戻の中央"], share), "",
            "## 材料ごとの見分けの力（AUC。0.5 = 見分けられない。0.5 より小さいのは、向きが逆）", "", common.table(["材料", "中身", *head], rows), "", "## 「見込みの払戻」で3つに分けたとき", "", common.table(["区分", "期間", "レース", *labels, "3連単の払戻の中央"], split), ""]
    (here.OUT / "12-堅い荒れるの見分け.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
