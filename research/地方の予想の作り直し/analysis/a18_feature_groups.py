"""材料（特徴量）の組ごとの効き方: その組を抜いたとき・その組だけにしたときの、能力の予想（オッズなし・1着）の当たり具合。

    uv run python "research/地方の予想の作り直し/analysis/a18_feature_groups.py"

- 2021 年までで学び、2022〜2023 年で確かめる（買い方を決める期間 2024 年〜 は見ない）。
- 速く回すため、木は 400 本・学ぶ速さ 0.1 に固定（本番の能力の予想より粗い。組どうしの比べに使う）。
- 物差し: 勝ち馬の対数尤度（レースの中で合計 1 にそろえた確率。高いほど良い）と、予想1位の勝率。
出力は reports/地方の予想の作り直し/12-材料の組ごとの効き方.md。
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a03_ability  # noqa: E402
import common  # noqa: E402

TRAIN_UNTIL, TEST_YEARS = 2021, (2022, 2023)
PARAMS = dict(a03_ability.LGB_PARAMS, learning_rate=0.1, objective="binary", metric="binary_logloss")
TREES = 400
#: 材料の組（上から順に当てはめて、最初に合った組に入れる）。名前は ``f_`` を外したもの。
GROUPS = [
    ("クラス・相手の強さ", r"^(class_|strength_|fig_vs_strength)"),
    ("適性（競馬場・距離・馬場）", r"^(venue_|distance_|going_|same_venue_runs5|wet_runs5|fig_best5_same_|fig_best5_near_distance)"),
    ("スピード指数", r"^fig_"),
    ("過去の人気とオッズ", r"^(log_odds_|pop_share_|beat_market_)"),
    ("着順と着差", r"^(finish_share_|wins_last5|top3_last|time_diff_|out_of_race_last5|win_rate_career|top3_rate_career)"),
    ("位置取りと上がり", r"^(early_share_|corner4_share_|closing_gain_|last3f_share_)"),
    ("騎手", r"^(jockey_|combo_|apprentice)"),
    ("調教師", r"^trainer_"),
    ("血統（父）", r"^sire_"),
    ("馬体重と斤量", r"^(carried|body_weight|weight_change)"),
    ("間隔とキャリア", r"^(interval_|runs_in_90d|runs_before|days_since_debut|field_last|field_change)"),
    ("展開（逃げ・先行の数）", r"^(front_|early_rank_in_field|early_known_share|lone_leader_gap|inside_and_fast)"),
    ("当日の傾向と枠", r"^(today_|post_bias|frame_no|post_share)"),
    ("レースの条件と馬の属性", r".*"),
]


def group_of(name: str) -> str:
    return next(group for group, pattern in GROUPS if re.match(pattern, name.removeprefix("f_")))


def score(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[float, float]:
    model = lgb.train(PARAMS, lgb.Dataset(train[features], train["won"]), num_boost_round=TREES)
    value = pd.Series(model.predict(test[features]), index=test.index).clip(lower=1e-6)
    share = value / value.groupby(test["race_id"]).transform("sum")
    winners = test["won"] == 1
    top = share.groupby(test["race_id"]).idxmax()
    return float(np.log(share[winners]).mean()), float(test.loc[top, "won"].mean())


def main() -> None:
    common.lower_priority()
    table, features = a03_ability.load()
    train = table[table["ran"] & (table["year"] <= TRAIN_UNTIL)]
    test = table[table["ran"] & table["year"].isin(TEST_YEARS)]
    groups: dict[str, list[str]] = {}
    for name in features:
        groups.setdefault(group_of(name), []).append(name)
    started = time.perf_counter()
    base = score(train, test, features)
    print(f"全部 {len(features)} 個: {base[0]:.4f}・{base[1]:.4f}（{time.perf_counter() - started:.0f} 秒）", flush=True)
    rows = [["全部の材料", len(features), f"{base[0]:.4f}", common.pct(base[1]), "－", "－", "－", "－"]]
    for group, _ in GROUPS:
        names = groups.get(group, [])
        if not names:
            continue
        without = score(train, test, [name for name in features if name not in names])
        alone = score(train, test, names)
        rows.append([group, len(names), f"{without[0]:.4f}", common.pct(without[1]), f"{without[0] - base[0]:+.4f}", f"{(without[1] - base[1]) * 100:+.2f}",
                     f"{alone[0]:.4f}", common.pct(alone[1])])
        print(f"{group}（{len(names)} 個）: 抜く {without[0] - base[0]:+.4f}・だけ {alone[0]:.4f}（{time.perf_counter() - started:.0f} 秒）", flush=True)
    out = ["# 材料の組ごとの効き方（オッズを使わない能力の予想・1着）", "",
           f"{TRAIN_UNTIL} 年までで学び、{TEST_YEARS[0]}〜{TEST_YEARS[-1]} 年（{test['race_id'].nunique():,} レース）で確かめた。対数尤度は高いほど良い。",
           "「抜いたときの差」がマイナスに大きい組ほど、ほかの材料で代わりがきかない。差がほぼ 0 の組は、抜いても予想は変わらない（ほかの材料と重なっている）。", "",
           common.table(["材料の組", "個数", "抜いたときの対数尤度", "抜いたときの1位の勝率", "抜いたときの差（対数尤度）", "抜いたときの差（1位の勝率・ポイント）",
                         "その組だけの対数尤度", "その組だけの1位の勝率"], rows), "",
           "組に入る材料: " + "／".join(f"{group}＝{'・'.join(name.removeprefix('f_') for name in names)}" for group, names in groups.items()), ""]
    (common.REPORTS / "12-材料の組ごとの効き方.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out[:6]))


if __name__ == "__main__":
    main()
