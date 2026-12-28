"""材料を足して効くか: 共通の先生の予想（確定オッズ）を出発点に、南関東ならではの材料（materials.py）の組を足し算で足す。

重みは「2022〜2024 年前半」（作る期間より前）で決め、「作る」で効き（差 ÷ 標準誤差 が 2 以上）を見て採否を決め、「選ぶ」では確かめるだけ。
木で足す形（組を全部入れた小さな木）も出す。出力は south/04-材料の効き.md。
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import setup

import a21_softmax
import common
import e03_models
from fitting import fit_weights

LEARN = ("2022-01-01", "2024-07-01")
SETS = {
    "クラスの体系と昇級・降級": ["g_cls_change", "g_cls_change3", "g_cls_last_vs_field", "g_moves_up_after_win"],
    "同じクラスの中の差（組の番号）": ["g_grp_change"],
    "4場の移動・場との相性・地元": ["g_venue_fit", "g_moved", "g_home_vs_field"],
    "転入初戦・2〜3戦目": ["g_first_south", "g_first_from_jra", "g_second_third", "g_trainer_first"],
    "その馬の、市場の見立てとの差の癖": ["g_horse_resid"],
    "当日の傾向（枠・前・騎手）": ["g_day_post", "g_day_front", "g_day_jockey"],
    "ナイターでの癖": ["g_night_fit"],
    "休み明け・連闘": ["g_rest", "g_quick", "g_trainer_rest"],
    "騎手・乗り替わり": ["g_jockey_resid", "g_jockey_change"],
}


def gains(rows: pd.DataFrame, before: np.ndarray, after: np.ndarray, spans: dict[str, tuple[str, str]]) -> list[str]:
    """勝ち馬の対数尤度の差 × 1000 と、差 ÷ 標準誤差。"""
    starts, won, out = a21_softmax.race_starts(rows["race_id"]), (rows["won"] == 1).to_numpy(), []
    gap = np.log(a21_softmax.group_softmax(after, starts)[won]) - np.log(a21_softmax.group_softmax(before, starts)[won])
    dates = rows.loc[won, "race_date"].to_numpy()
    for first, end in spans.values():
        some = gap[(dates >= first) & (dates < end)]
        out.append(f"{some.mean() * 1000:+.2f}（{some.mean() / (some.std() / len(some) ** 0.5 + 1e-12):+.1f}）")
    return out


def main() -> None:
    common.lower_priority()
    rows = e03_models.table().merge(pd.read_parquet(setup.DATA / "materials.parquet"), on=["race_id", "horse_no"], how="left").sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    names = [name for group in SETS.values() for name in group]
    learn = ((rows["race_date"] >= LEARN[0]) & (rows["race_date"] < LEARN[1])).to_numpy()
    scale = rows.loc[learn, names].std()
    x = (rows[names].fillna(0.0) / scale).to_numpy(float)
    offset = rows["lm"].to_numpy(float) + rows[[f"s{seed}" for seed in range(1, 6)]].mean(axis=1).to_numpy(float)
    won = (rows["won"] == 1).to_numpy()
    spans = {"学ぶ期間（2022〜24年前半）": LEARN, **setup.PERIODS}
    lines = []
    for title, group in [*SETS.items(), ("全部", names)]:
        at = [names.index(name) for name in group]
        weights = fit_weights(x[learn][:, at], offset[learn], a21_softmax.race_starts(rows.loc[learn, "race_id"]), won[learn].astype(float))
        lines.append([title, "・".join(f"{name[2:]} {weight:+.3f}" for name, weight in zip(group, weights)) if len(group) < 8 else "－", *gains(rows, offset, offset + x[:, at] @ weights, spans)])
        print(lines[-1], flush=True)
    trees = names + ["g_cls", "g_grp", "g_south_runs", "g_hour", "g_day_fav", "g_home_share"]
    train = rows[learn]
    starts, label, start_from = a21_softmax.race_starts(train["race_id"]), won[learn].astype(float), offset[learn]

    def objective(preds: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = a21_softmax.group_softmax(preds + start_from, starts)
        return p - label, np.maximum(p * (1 - p), 1e-6)

    model = lgb.train({"objective": objective, "learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 400, "lambda_l2": 50.0, "feature_fraction": 0.6, "num_threads": 4, "verbose": -1, "seed": 1},
                      lgb.Dataset(train[trees], label), num_boost_round=80)
    lines.append(["全部を小さな木で（クラス・時刻・人気馬の当日の成績も）", "－", *gains(rows, offset, offset + model.predict(rows[trees], raw_score=True), spans)])
    text = common.table(["足す材料", "重み（1標準偏差あたり）", *[f"{name} 差×1000（÷標準誤差）" for name in spans]], lines)
    (setup.OUT / "04-材料の効き.md").write_text("# 南関東ならではの材料を足した効き（確定オッズ・共通の先生を出発点に）\n\n採る線（先に決めた）: 作る期間の 差÷標準誤差 が +2 以上で、選ぶ期間も同じ向き。\n\n" + text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
