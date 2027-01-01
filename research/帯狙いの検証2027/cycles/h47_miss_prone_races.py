"""入口 H47: 予想が自分の見込み以上に外れるレースを、発走前の材料から見分けられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h47_miss_prone_races.py

- 先に ``h44_new_materials.py`` を動かしておく（出走馬の集まりの材料に使う）。
- 外れの度合い = −log（重ねた確率が勝ち馬に置いた確率）− その確率の並びのエントロピー（見込みどおりに外れているなら平均 0）。
- 補助モデル（レースの単位の木）は、当てる年 T を T−2 年までで学び T−1 年で止める。「外しやすい」の線は、T−1 年の見立ての上位 20% の点。
- 主な指標は、確かめる期間の「外しやすいと見たレース」と残りのレースの、外れの度合いの平均の差。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H47-外しやすいレース.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_slope_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h44_new_materials import new_materials  # noqa: E402
from 帯狙いの検証2027.cycles.miss_race_table import MARKET_MATERIALS, PLAIN_MATERIALS, miss_race_table  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import stack_forward  # noqa: E402

#: 補助モデルの学習の値（1通り）・木の上限・止めどきの待ち。
PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 10.0, "seed": 20270102, "verbosity": -1, "num_threads": 8}
_ROUNDS, _PATIENCE = 1000, 50
#: 補助モデルを当てる年と、「外しやすい」と見る割合。
TEST_YEARS, FLAGGED_SHARE = (2023, 2024, 2025, 2026), 0.2
#: 大きく外したレースと見る割合（診断）。
_BIG_SHARE = 0.05
_FIRST_YEAR = 2021
_SEARCH, _CONFIRM = "探す", "確かめる"
_TARGET = "外れの度合い"
_FROM_FEATURES = ["condition_order", "month", "ハンデ戦", "age"]
_FROM_MATERIALS = ["強さ", "強さ_走数", "先行争いの厳しさ", "前に行く馬の数", "今日_内の傾き", "今日_前の傾き", "今日_本数"]
_VERSIONS = {"オッズを使わない材料だけ": list(PLAIN_MATERIALS), "市場の形も足した版": [*PLAIN_MATERIALS, *MARKET_MATERIALS]}
_MAIN = "オッズを使わない材料だけ"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    races = race_rows()
    text = ["# H47 外しやすいレース（予想が自分の見込み以上に外れるレースを発走前に見分ける）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 外れの度合いの出方（年ごと。平均が 0 なら見込みどおり）", "",
            races.groupby("year").agg(レース=(_TARGET, "size"), 外れの度合い=(_TARGET, "mean"), 市場の外れの度合い=("市場の外れの度合い", "mean"), 上積み=("上積み", "mean")).round(4).to_markdown(), ""]
    for version, materials in _VERSIONS.items():
        scored = with_forecast(races, materials)
        text += [f"## {version}: 外しやすいと見たレース（見立ての上位 {FLAGGED_SHARE:.0%}）と残りのレース", "",
                 ("主な指標は、確かめる期間の行。" if version == _MAIN else "並べるだけ（合格の根拠にしない）。"), "",
                 pd.DataFrame([flag_row(scored[scored["period"] == period], period) for period in (_CONFIRM, _SEARCH)]).to_markdown(index=False), "",
                 pd.DataFrame([side_row(scored[scored["period"] == period], period, flagged) for period in (_CONFIRM, _SEARCH) for flagged in (True, False)]).to_markdown(index=False), "",
                 "効いた材料（最後の年のモデル。割れ目で減らした損失の割合）", "", scored.attrs["importance"].head(8).round(3).to_markdown(), ""]
    early = races[races["year"] <= 2024]
    text += ["## 診断: 大きく外したレース（外れの度合いの上位 5%。2021〜2024年）が、どの条件に多いか", "", "値は、その条件のレースのうち大きく外したレースの割合（全体は 5%）。", "",
             pd.DataFrame(big_miss_rows(early)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H47-外しやすいレース.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def race_rows() -> pd.DataFrame:
    """レースの単位の表（``miss_race_table`` の列 ＋ year・period）。重ねた確率は今の形（10個・重みは前の年まで）。"""
    columns = [*G_COLUMNS, *T_COLUMNS]
    frame = complete_races(variant_horses(), ["q_final", *columns])
    horses, features, _ = common_table()
    more = pd.concat([horses[["race_id", "no"]], features[_FROM_FEATURES].reset_index(drop=True), new_materials()[_FROM_MATERIALS].reset_index(drop=True)], axis=1)
    frame = frame.merge(more, on=["race_id", "no"], how="left")
    score = stack_forward(frame, columns)
    races = miss_race_table(frame, score.probability, score.extra, G_COLUMNS, T_COLUMNS)
    races["year"], races["period"] = races["date"].dt.year, period_names(races["date"])
    return races


def with_forecast(races: pd.DataFrame, materials: list[str]) -> pd.DataFrame:
    """当てる年ごとに補助モデルを学び、見立て（``見立て``）と、外しやすいと見たか（``外しやすい``）を付けた、当てた年の行だけの表。"""
    parts, importance = [], None
    for test_year in TEST_YEARS:
        train = races[(races["year"] >= _FIRST_YEAR) & (races["year"] <= test_year - 2)]
        valid, test = races[races["year"] == test_year - 1], races[races["year"] == test_year].copy()
        train_set = lgb.Dataset(train[materials], label=train[_TARGET])
        model = lgb.train(PARAMS, train_set, num_boost_round=_ROUNDS, valid_sets=[lgb.Dataset(valid[materials], label=valid[_TARGET], reference=train_set)],
                          callbacks=[lgb.early_stopping(_PATIENCE, verbose=False)])
        line = float(np.quantile(model.predict(valid[materials], num_iteration=model.best_iteration), 1.0 - FLAGGED_SHARE))
        test["見立て"] = model.predict(test[materials], num_iteration=model.best_iteration)
        test["外しやすい"] = test["見立て"] >= line
        parts.append(test)
        gain = pd.Series(model.feature_importance("gain", iteration=model.best_iteration), index=materials, name="割合")
        importance = (gain / max(float(gain.sum()), 1e-12)).sort_values(ascending=False)
        print({"当てる年": test_year, "学習のレース": len(train), "木の数": int(model.best_iteration), "外しやすいと見た割合": round(float(test["外しやすい"].mean()), 3)}, flush=True)
    table = pd.concat(parts, ignore_index=True)
    table.attrs["importance"] = importance
    return table


def flag_row(part: pd.DataFrame, period: str) -> dict[str, object]:
    """外しやすいと見たレースと残りのレースの、外れの度合いの平均の差（開催日ごとの引き直し）と、見立てと実際の相関。"""
    flagged = part["外しやすい"].to_numpy(dtype=float)
    gap = day_slope_interval(flagged, part[_TARGET].to_numpy(), part["date"].to_numpy())
    return {"期間": period, "レース": len(part), "外しやすいと見た割合": round(float(flagged.mean()), 3), "外れの度合いの差（外しやすい − 残り）": round(gap["傾き"], 4),
            "90%の幅（下）": round(gap["90%の幅（下）"], 4), "90%の幅（上）": round(gap["90%の幅（上）"], 4), "片側のp": round(gap["片側のp"], 5),
            "見立てと実際の相関": round(float(np.corrcoef(part["見立て"], part[_TARGET])[0, 1]), 4)}


def side_row(part: pd.DataFrame, period: str, flagged: bool) -> dict[str, object]:
    side = part[part["外しやすい"] == flagged]
    gain = day_mean_interval(side["上積み"].to_numpy(), side["date"].to_numpy())
    return {"期間": period, "側": "外しやすい" if flagged else "残り", "レース": len(side), "外れの度合い": round(float(side[_TARGET].mean()), 4),
            "市場の外れの度合い": round(float(side["市場の外れの度合い"].mean()), 4), "上積み（市場との差）": round(gain["平均"], 4), "上積みの90%の幅": f"{gain['90%の幅（下）']:+.4f}〜{gain['90%の幅（上）']:+.4f}",
            "いちばん上の馬の勝率": round(float(side["いちばん上の馬が勝った"].mean()), 3), "その見込み": round(float(side["いちばん上の馬の確率"].mean()), 3)}


def big_miss_rows(races: pd.DataFrame) -> list[dict[str, object]]:
    """条件ごとの、大きく外したレースの割合。"""
    big = races[_TARGET] >= races[_TARGET].quantile(1.0 - _BIG_SHARE)
    groups = {
        "芝ダ": np.where(races["芝"] > 0, "芝", "ダート"), "頭数": pd.cut(races["出走頭数"], [0, 9, 13, 16, 30], labels=["9頭まで", "10〜13頭", "14〜16頭", "17頭から"]).astype(str),
        "距離": pd.cut(races["距離"], [0, 1400, 1800, 2200, 5000], labels=["1400mまで", "1800mまで", "2200mまで", "それより長い"]).astype(str),
        "クラス": races["クラス"].round().astype(int).astype(str), "2歳戦": np.where(races["2歳戦"] > 0, "2歳戦", "それ以外"), "ハンデ戦": np.where(races["ハンデ戦"] > 0, "ハンデ戦", "それ以外"),
        "馬場状態": races["馬場状態"].round().astype(int).astype(str), "走数の少ない馬": pd.cut(races["走数の少ない馬の割合"], [-0.01, 0.1, 0.5, 1.0], labels=["1割まで", "5割まで", "それより多い"]).astype(str),
        "予想のいちばん高い確率": pd.cut(races["予想のいちばん高い確率"], [0, 0.2, 0.3, 0.45, 1.0], labels=["0.2まで", "0.3まで", "0.45まで", "それより高い"]).astype(str),
    }
    rows = []
    for name, labels in groups.items():
        table = pd.DataFrame({"label": labels, "big": big.to_numpy(), "miss": races[_TARGET].to_numpy()}).groupby("label").agg(レース=("big", "size"), 割合=("big", "mean"), 外れの度合い=("miss", "mean"))
        rows.extend({"切り口": name, "条件": label, "レース": int(row["レース"]), "大きく外した割合": round(float(row["割合"]), 3), "外れの度合いの平均": round(float(row["外れの度合い"]), 4)}
                    for label, row in table.iterrows())
    return rows


if __name__ == "__main__":
    main()
