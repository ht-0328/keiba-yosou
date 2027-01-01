"""入口 H13: 長い表（2017年〜2026年9月）と短い表（〜2026年12月13日）の両方にある材料だけで、確定の市場の読み違いを学ぶモデル（1着・3着以内）を作る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h13_residual_common.py

- 学ぶのは長い表。3回に分けて学び直す（当てる年の2年前までで学習・前の年で止めどきを決める・その年に当てる）。学習の値は H09 と同じ。
- 2026年のモデルは、短い表の 2026年10月〜12月13日の馬にも当てる（長い表に無い期間）。
- 両方の表にある同じ馬の行で、値が食い違う列（行の 1% 以上）は材料から外す（同じ名前でも作り方が違う列を入れないため）。
3連単での確かめは ``h11_residual_trifecta.py`` が読む。
出るもの（Git 対象外）: ``cache/H13-市場の残りの倍率.parquet`` と ``reports/帯狙い/2027検証/研究/H13-両方の表にある材料のモデル.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h09_market_residual import ODDS_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.harville_top3 import harville_top3  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402

_LONG = REPORTS / "既存モデルの改善" / "tables" / "ascore_race_day"
_SHORT = REPORTS / "発走前のオッズで学び直す" / "tables" / "発走前.pkl"
_TEST_YEARS = (2024, 2025, 2026)
#: 長い表に無い期間（短い表から足す行）の最初の日と、列を外す食い違いの割合。
_EXTRA_FIRST, _MISMATCH = np.datetime64("2026-10-01"), 0.01
_TARGETS = (("g_win", "won", "q_final"), ("g_top3", "placed", "top3_final"))
_KEY = ["鍵_レース", "鍵_馬番"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    long_ids, long_features, long_targets, long_eval = (pd.read_pickle(_LONG / f"{name}.pkl") for name in ("ids", "features", "targets", "evaluation"))
    short = pd.read_pickle(_SHORT)
    columns, dropped = _common_columns(long_ids, long_features, short)
    extra = (short.ids["開催日"].to_numpy().astype("datetime64[D]") >= _EXTRA_FIRST)
    horses = pd.concat([_horses(long_ids, long_targets, long_eval), _horses(short.ids[extra], short.targets[extra], short.evaluation[extra])], ignore_index=True)
    features = _categories(pd.concat([long_features[columns], short.features.loc[extra, columns]], ignore_index=True))
    usable = horses["q_final"].notna().to_numpy()
    year = horses["date"].dt.year.to_numpy()
    notes = []
    for column, label, base in _TARGETS:
        horses[column] = np.nan
        start = logit(horses[base].to_numpy())
        for test_year in _TEST_YEARS:
            train, valid, test = usable & (year <= test_year - 2), usable & (year == test_year - 1), usable & (year == test_year)
            horses.loc[test, column], rounds = ResidualTrainer().fit_predict(features, horses[label].to_numpy(), start, train, valid, test)
            notes.append({"目的": label, "当てる年": test_year, "学習の行": int(train.sum()), "止めどきの行": int(valid.sum()), "当てる行": int(test.sum()), "木の数": rounds})
            print(notes[-1], flush=True)
    scored = horses[horses["g_win"].notna()].reset_index(drop=True)
    scored.to_parquet(CACHE / "H13-市場の残りの倍率.parquet", index=False)
    text = ["# H13 両方の表にある材料だけで、長い表から学ぶモデル（1着・3着以内）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"材料の数: {len(columns)}。値が食い違うので外した列: {dropped}。", "", pd.DataFrame(notes).to_markdown(index=False), "",
            "## 勝ち馬に付けていた確率の対数の、確定の単勝の市場そのままとの差（1着の倍率そのまま。レースごと）", "", pd.DataFrame(_win_gains(scored)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H13-両方の表にある材料のモデル.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _common_columns(long_ids: pd.DataFrame, long_features: pd.DataFrame, short) -> tuple[list[str], list[str]]:
    """両方の表にある、そのレースのオッズを含まない列。同じ馬の行で値が食い違う列は外す。（使う列, 外した列）。"""
    names = [name for name in long_features.columns if name in short.features.columns and name not in ODDS_COLUMNS]
    both = _keyed(long_ids, long_features[names]).merge(_keyed(short.ids, short.features[names]), on=_KEY, suffixes=("_長", "_短"))
    dropped = []
    for name in names:
        one, other = both[f"{name}_長"], both[f"{name}_短"]
        if str(one.dtype) in ("str", "object", "string"):
            same = (one.astype(object) == other.astype(object)) | (one.isna() & other.isna())
        else:
            same = np.isclose(one.to_numpy(dtype=float), other.to_numpy(dtype=float), rtol=1e-6, atol=1e-9, equal_nan=True)
        if 1.0 - float(np.mean(same)) >= _MISMATCH:
            dropped.append(name)
    return [name for name in names if name not in dropped], dropped


def _keyed(ids: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """材料の表の前に、突き合わせの鍵（レースと馬番。材料の列の名前と重ならない名前にする）を付ける。"""
    keys = pd.DataFrame({_KEY[0]: ids["レースID"].to_numpy(), _KEY[1]: ids["馬番"].to_numpy()})
    return pd.concat([keys, features.reset_index(drop=True)], axis=1)


def _horses(ids: pd.DataFrame, targets: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    """馬の単位の表: race_id・date・no・won・placed・final_odds・q_final（レースで合計 1）・top3_final（Harville の3着以内の確率）。"""
    frame = pd.DataFrame({
        "race_id": ids["レースID"].to_numpy(), "date": ids["開催日"].to_numpy().astype("datetime64[D]"), "no": ids["馬番"].to_numpy(),
        "won": targets["1着"].to_numpy() == 1, "placed": targets["3着以内"].to_numpy() == 1, "final_odds": evaluation["確定の単勝オッズ"].to_numpy(dtype=float),
    })
    inverse = 1.0 / frame["final_odds"].where(frame["final_odds"] > 0)
    frame["q_final"] = inverse / inverse.groupby(frame["race_id"]).transform("sum")
    frame["top3_final"] = frame.groupby("race_id")["q_final"].transform(_top3)
    return frame


def _top3(win: pd.Series) -> np.ndarray:
    """1レースの3着以内の確率（確定の単勝の無い馬は NaN のまま）。"""
    result = np.full(len(win), np.nan)
    known = win.notna().to_numpy()
    if known.sum() >= 3:
        result[known] = harville_top3(win.to_numpy()[known])
    return result


def _categories(features: pd.DataFrame) -> pd.DataFrame:
    """文字の列を種類の列に直す（2つの表をつないだあとに直すので、種類の並びが表ごとにずれない）。"""
    for name in features.columns[features.dtypes.astype(str).isin(["str", "object", "string"])]:
        features[name] = features[name].astype("category")
    return features


def _win_gains(scored: pd.DataFrame) -> list[dict[str, object]]:
    raw = 1.0 / (1.0 + np.exp(-(logit(scored["q_final"].to_numpy()) + scored["g_win"].to_numpy())))
    probability = raw / pd.Series(raw).groupby(scored["race_id"].to_numpy()).transform("sum").to_numpy()
    one_winner = scored.groupby("race_id")["won"].transform("sum").to_numpy() == 1
    won = scored["won"].to_numpy() & one_winner & scored["q_final"].notna().to_numpy()
    gain = np.log(probability[won]) - np.log(scored["q_final"].to_numpy()[won])
    days, years = scored["date"].to_numpy()[won], scored["date"].dt.year.to_numpy()[won]
    early = days < _EXTRA_FIRST
    rows = [{"期間": "合計", **_rounded(day_mean_interval(gain, days))}]
    rows += [{"期間": str(value), **_rounded(day_mean_interval(gain[years == value], days[years == value]))} for value in _TEST_YEARS]
    rows.append({"期間": "2025年1月〜2026年9月（H09 と同じ期間）", **_rounded(day_mean_interval(gain[(years >= 2025) & early], days[(years >= 2025) & early]))})
    rows.append({"期間": "2026年10月〜12月13日（短い表の行）", **_rounded(day_mean_interval(gain[~early], days[~early]))})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
