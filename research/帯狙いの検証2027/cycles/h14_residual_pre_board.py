"""入口 H14: 倍率（確定の市場の読み違いを学んだもの）で選んだ組を、発走前の板で買う通しの確かめ。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h14_residual_pre_board.py

- 期間: 発走前の3連単の板と H13 の倍率の両方がある 2026年10月4日〜12月13日。
- 確率 ∝ 発走前の市場^1.02 × exp(0.95×1着の馬の倍率の対数 + 0.51×2着 + 0.44×3着)（H13 の形を 2024年で決めた重みのまま）。
- 買い方「残」: 合わせた確率 ÷ 発走前の市場 が線以上の組を、発走前のオッズの低い順に、余裕 1.15 の金額で 1万円まで。
  線は、買える組のあるレースが1開催日に2つ前後になる値を、候補から数だけを見て選ぶ（探す期間。当たり外れは見ない）。
- 見込みは2通りで数える: 「市場」= 確定の市場の確率、「倍率」= 確定の市場^1.02 × 同じ倍率（H11・H13 が正しければ、の数え方）。
先に ``h13_residual_common.py`` を動かしておく。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H14-倍率で選んで発走前の板で買う.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.obi_rules import OBI_YEN, RACE_BUDGET_YEN, RACES_PER_DAY, SECOND_FLOOR, SECOND_MAX_ODDS, VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, FORECASTS, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.analysis.pre_race_combos import PreRaceCombos  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import normalized, settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import take_races  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402

#: 固定した値（2027-01-01）: 市場の重み・1〜3着の馬の倍率の重み（H13 の形を 2024年で決めた値）、余裕（H05）、線の候補、買うオッズの上限。
MARKET_WEIGHT, PLACE_WEIGHTS, MARGIN = 1.02, (0.95, 0.51, 0.44), 1.15
LINES, MAX_ODDS = (1.15, 1.2, 1.25, 1.3), 1000.0
_EXPLORE_LAST = np.datetime64("2026-11-29")
_BLEND = (0.63214, 0.37327, 0.80971)
_MAX_NO, _FLOOR = 18, 1e-12


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    combos, final, dropped = PreRaceCombos(LATE, FORECASTS).build()
    races, score = _scores(combos)
    final = final[np.concatenate([np.arange(combos.starts[at], combos.starts[at + 1]) for at in races])]
    combos = take_races(combos, races)
    starts = combos.starts
    odds, q10 = combos.odds.astype(np.float64), combos.q.astype(np.float64)
    q_final = normalized(np.where(final > 0, 1.0 / np.maximum(final, _FLOOR), 0.0), starts)
    p_pre = normalized(np.exp(MARKET_WEIGHT * np.log(q10) + score), starts)
    p_ref = normalized(np.where(q_final > 0, np.exp(MARKET_WEIGHT * np.log(np.maximum(q_final, _FLOOR)) + score), 0.0), starts)
    tilt = p_pre / q10
    blend = normalized(np.exp(_BLEND[0] * np.log(q10) + _BLEND[1] * np.log(np.maximum(combos.hv, _FLOOR)) + _BLEND[2] * combos.lr), starts)
    stake15, stake25 = obi_stake(odds, MARGIN), obi_stake(odds, VIRTUAL_MARGIN)
    everything = np.ones(len(odds), dtype=bool)
    rules = {
        "今の決まり（市・余裕 1.25）": (q10 / stake25, stake25, everything),
        "合2（仮想運用）": (blend / stake25, stake25, (blend * odds >= SECOND_FLOOR) & (odds < SECOND_MAX_ODDS)),
        "低い順・余裕 1.15（H05）": (-odds, stake15, everything),
    }
    rules.update({f"残（線 {line}）": (-odds, stake15, (tilt >= line) & (odds < MAX_ODDS)) for line in LINES})
    measures = {"市場": q_final, "倍率": p_ref}
    tables = {name: settle_races(combos, final, rule_score, stake, allowed, measures) for name, (rule_score, stake, allowed) in rules.items()}
    explore = combos.dates <= _EXPLORE_LAST
    counts, chosen = _choose_line(tables, combos.dates, explore)
    text = ["# H14 倍率で選んだ組を、発走前の板で買う（通しの確かめ）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: {combos.race_count}（{combos.dates.min()}〜{combos.dates.max()}。開催日 {len(np.unique(combos.dates))}）。予想の都合で除いたレース: {dropped}。", "",
            "## 1. 線ごとの、買える組のあるレースの数（探す期間。これで線を選んだ）", "", counts.to_markdown(index=False), "", f"選んだ線: {chosen}", "",
            "## 2. 買い方ごとの成績（全部の期間。買える組のあるレースを全部、1万円まで買ったとして）", "", summary_table(tables).to_markdown(index=False), "",
            "## 3. 買った組の「確定オッズ ÷ 発走前のオッズ」（確定の市場の確率で重み付け）の、同じレースの 100〜1,000倍の全部の組との差", "",
            drift_table(combos, final, q_final, tables).to_markdown(index=False), "",
            "## 4. 倍率の効き目の診断（確定の市場 × 倍率 の、当たった組の対数の確率の、確定の市場そのままとの差）", "",
            pd.DataFrame([_ratio_check(combos, q_final, p_ref)]).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H14-倍率で選んで発走前の板で買う.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _scores(combos) -> tuple[np.ndarray, np.ndarray]:
    """倍率が全部の馬でそろうレースの番号と、そのレースの組ごとの「重み × 倍率の対数」の合計。"""
    multipliers = pd.read_parquet(CACHE / "H13-市場の残りの倍率.parquet", columns=["race_id", "no", "g_win"])
    race_of = pd.Series(np.arange(combos.race_count), index=combos.rids.astype(str))
    known = multipliers[multipliers["race_id"].isin(race_of.index)]
    table = np.full((combos.race_count, _MAX_NO + 1), np.nan)
    table[race_of.reindex(known["race_id"]).to_numpy(), known["no"].to_numpy()] = known["g_win"].to_numpy()
    logs = table[combos.race_of_row()[:, None], combos.h.astype(np.int64)]
    complete = np.logical_and.reduceat(np.isfinite(logs).all(axis=1), combos.starts[:-1])
    rows = np.repeat(complete, np.diff(combos.starts))
    return np.flatnonzero(complete), logs[rows] @ np.asarray(PLACE_WEIGHTS)


def _choose_line(tables: dict[str, pd.DataFrame], dates: np.ndarray, explore: np.ndarray) -> tuple[pd.DataFrame, float]:
    """探す期間で、買える組のあるレースが1開催日に ``RACES_PER_DAY`` にいちばん近い線。"""
    days = len(np.unique(dates[explore]))
    rows = [{"線": line, "開催日": days, "買える組のあるレース": int((tables[f"残（線 {line}）"]["投資"][explore] > 0).sum())} for line in LINES]
    counts = pd.DataFrame(rows)
    counts["1開催日あたり"] = (counts["買える組のあるレース"] / days).round(2)
    return counts, float(counts.loc[(counts["1開催日あたり"] - RACES_PER_DAY).abs().idxmin(), "線"])


def summary_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, table in tables.items():
        bought = table[table["投資"] > 0]
        invested = max(float(bought["投資"].sum()), 1.0)
        rows.append({"買い方": name, "買ったレース": len(bought), "1レースの投資": round(bought["投資"].mean()) if len(bought) else 0,
                     "1レースの組": round(bought["組"].mean(), 1) if len(bought) else 0,
                     "届く割合（市場）": round(bought["帯の見込み（市場）"].sum() / max(bought["当たる見込み（市場）"].sum(), _FLOOR), 3),
                     "帯の見込み（市場・100万円あたり）": round(bought["帯の見込み（市場）"].sum() / invested * 1e6, 3),
                     "見込みの回収率（市場）": round(bought["見込みの払戻（市場）"].sum() / invested, 3),
                     "帯の見込み（倍率・100万円あたり）": round(bought["帯の見込み（倍率）"].sum() / invested * 1e6, 3),
                     "見込みの回収率（倍率）": round(bought["見込みの払戻（倍率）"].sum() / invested, 3),
                     "実際の的中": int(bought["的中"].sum()), "実際の帯": int(bought["帯"].sum()), "実際の回収率": round(bought["払戻"].sum() / invested, 3)})
    return pd.DataFrame(rows)


def drift_table(combos, final: np.ndarray, q_final: np.ndarray, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """買い方ごとに、レースごとの（買った組の平均 − そのレースの 100〜1,000倍の全部の組の平均）を、開催日の引き直しで見る。"""
    odds = combos.odds.astype(np.float64)
    moved = np.where(odds > 0, final / np.maximum(odds, _FLOOR), 0.0)
    rows = []
    for name, table in tables.items():
        gaps, days = [], []
        for at, picked in enumerate(table["picked"]):
            part = np.arange(combos.starts[at], combos.starts[at + 1])
            field = part[(odds[part] >= OBI_YEN * MARGIN / RACE_BUDGET_YEN) & (odds[part] < MAX_ODDS) & (q_final[part] > 0)]
            held = picked[q_final[picked] > 0] if len(picked) else picked
            if len(held) == 0 or len(field) == 0:
                continue
            gaps.append(np.average(moved[held], weights=q_final[held]) - np.average(moved[field], weights=q_final[field]))
            days.append(combos.dates[at])
        if len(gaps) >= 5:
            rows.append({"買い方": name, **{key: value if key == "レース" else round(value, 4) for key, value in day_mean_interval(np.array(gaps), np.array(days)).items()}})
    return pd.DataFrame(rows).drop(columns=["片側のp"])


def _ratio_check(combos, q_final: np.ndarray, p_ref: np.ndarray) -> dict[str, float]:
    rows_hit = np.flatnonzero((combos.payout > 0) & (q_final > 0))
    gain = np.log(p_ref[rows_hit]) - np.log(q_final[rows_hit])
    return {key: value if key == "レース" else round(value, 5) for key, value in day_mean_interval(gain, combos.dates[combos.race_of_row()[rows_hit]]).items()}


if __name__ == "__main__":
    main()
