"""入口 H23: レースを点数の高い順に絞るほど、当たり方と回収率が良くなるかを見る（大勝負のレースを選べるか）。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h23_narrowing_races.py

先に ``h20_confidence_model.py`` と ``h21_model_agreement.py`` を動かしておく（馬ごとの点数を読む）。
- 組の確率 ∝ 確定の3連単の市場^w × exp(a × 1着の馬の点数 + b × 2着 + c × 3着)。重みは前の年の1年で決める（当てるのは 2022年〜2026年9月）。
- レースの点数 = 帯の買い目（100〜1,000倍の組を、合わせた確率 ÷ 市場 の高い順に、帯に要る金額（余裕 1.15）で 1万円まで）の見込みの回収率。
- 点数を作るのに確定の板を使うので、買い方の成績ではなく診断（発走前の板での確かめは別の入口）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H23-レースを絞る.md`` と、レースごとの表（``cache/H23-レースの点数.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_masks  # noqa: E402

#: 点数の形（名前 → とっておいた表と列）。
FORMS = {"倍率だけ": ("H20-信頼度を入れた倍率.parquet", "e_fixed"), "一致を入れる": ("H21-一致を入れた倍率.parquet", "e_agree"),
         "5つの系統を重ねる": ("H21-一致を入れた倍率.parquet", "e_stack")}
#: 混ざりの無い点数（短い表にもある材料だけで学んだ系統のモデルを重ねたもの。``h24_stacked_common.py`` がとっておく）。
#: 上の3つの形は、「展開の予想」の列を通じて確定オッズを間接的に含む（docs/04 の H21・H23 の行）。数え直しは ``h25_tail_calibration.py``。
CLEAN_FORM = ("重ねる（混ざりの無い材料）", "H24-重ねた点数（共通の材料）.parquet", "e_stack")
#: 組の表を読む年（最初の年は重みを決めるのにだけ使う）。
YEARS = (2021, 2022, 2023, 2024, 2025, 2026)
#: 帯の買い目の余裕と買うオッズの範囲、割安と見る線、主な指標で比べる段。
MARGIN, ODDS_RANGE, VALUE_LINE, MAIN_TIER = 1.15, (100.0, 1000.0), 1.2, 0.1
FILE = "H23-レースの点数.parquet"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = form_scores()
    cache = ComboYearCache(COMBOS, CACHE)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in FORMS}
    weights_note = []
    previous = None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, list(FORMS))
        if previous is not None:
            for name in FORMS:
                weights = ConditionalLogit().fit(combo_features(previous, name), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
                probability = ConditionalLogit.probability(combo_features(current, name), weights, current[0].starts[:-1])
                tables[name].append(race_rows(current[0], probability))
                weights_note.append({"形": name, "当てる年": year, "決めた重み（市場・1着・2着・3着）": str([round(float(value), 2) for value in weights])})
                print(weights_note[-1], flush=True)
        previous = current
    merged = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    pd.concat([table.assign(形=name) for name, table in merged.items()], ignore_index=True).to_parquet(CACHE / FILE, index=False)
    text = ["# H23 レースを点数の高い順に絞るほど、当たり方と回収率が良くなるか", "", "JV-Data 由来の値を含むため Git の対象外。点数は確定の板で作った（診断）。", "",
            pd.DataFrame(weights_note).to_markdown(index=False), "",
            f"## 1. 主な指標: 点数の上位 {int(MAIN_TIER * 100)}% のレースの上積みと、残りのレースの上積みの差", "", pd.DataFrame([main_row(name, table) for name, table in merged.items()]).to_markdown(index=False), ""]
    for name, table in merged.items():
        text += [f"## 2. 絞りの段ごと（{name}）", "", pd.DataFrame(tier_summary(table)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H23-レースを絞る.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def form_scores() -> pd.DataFrame:
    """馬ごとの点数（列は ``FORMS`` の名前）。"""
    frames = [pd.read_parquet(CACHE / file, columns=["race_id", "no", column]).rename(columns={column: name}).set_index(["race_id", "no"]) for name, (file, column) in FORMS.items()]
    return pd.concat(frames, axis=1, join="inner").reset_index()


def combo_features(year: tuple[ComboYear, dict[str, np.ndarray]], name: str) -> np.ndarray:
    combos, logs = year
    return np.column_stack([np.log(combos.q.astype(np.float64)), logs[name]])


def race_rows(combos: ComboYear, probability: np.ndarray) -> pd.DataFrame:
    """レースごとの、点数（帯の買い目の見込みの回収率）・上積み・帯の買い目の成績・割安と見る組の成績。"""
    market, odds = combos.q.astype(np.float64), combos.odds.astype(np.float64)
    tilt = probability / market
    inside = (odds >= ODDS_RANGE[0]) & (odds < ODDS_RANGE[1])
    settled = settle_races(combos, odds, tilt, obi_stake(odds, MARGIN), inside, {"合": probability, "市": market})
    band, hit, starts = inside & (tilt >= VALUE_LINE), combos.payout > 0, combos.starts[:-1]
    table = pd.DataFrame({
        "rid": combos.rids, "date": combos.dates, "上積み": winner_log(combos, probability) - winner_log(combos, market),
        "点数": settled["見込みの払戻（合）"] / settled["投資"].where(settled["投資"] > 0),
        "投資": settled["投資"], "払戻": settled["払戻"], "帯": settled["帯"], "的中": settled["的中"],
        "見込みの払戻": settled["見込みの払戻（合）"], "見込みの払戻（市場）": settled["見込みの払戻（市）"], "見込みの的中": settled["当たる見込み（合）"],
        "割安の組": np.add.reduceat(band.astype(np.float64), starts), "割安の見込み": np.add.reduceat(np.where(band, probability, 0.0), starts),
        "割安の的中": np.add.reduceat((band & hit).astype(np.float64), starts), "割安の払戻": np.add.reduceat(np.where(band, combos.payout.astype(np.float64), 0.0), starts),
    })
    return table[table["上積み"].notna() & table["点数"].notna()].reset_index(drop=True)


def main_row(name: str, table: pd.DataFrame) -> dict[str, object]:
    """点数の上位のレースの上積みの平均 − 残りの平均（レースごとの値に重みを掛けた平均として、開催日の引き直しで幅を出す）。"""
    top = tier_masks(table["点数"].to_numpy(), table["date"].dt.year.to_numpy())[MAIN_TIER]
    share = top.mean()
    weighted = table["上積み"].to_numpy() * np.where(top, 1.0 / share, -1.0 / (1.0 - share))
    interval = day_mean_interval(weighted, table["date"].to_numpy())
    return {"形": name, "レース": len(table), "全部の上積み": round(float(table["上積み"].mean()), 5), "上位の上積み": round(float(table["上積み"][top].mean()), 5),
            "残りの上積み": round(float(table["上積み"][~top].mean()), 5), "差": round(interval["平均"], 5), "90%の幅（下）": round(interval["90%の幅（下）"], 5),
            "90%の幅（上）": round(interval["90%の幅（上）"], 5), "片側のp": round(interval["片側のp"], 5)}


def tier_summary(table: pd.DataFrame) -> list[dict[str, object]]:
    span = max((table["date"].max() - table["date"].min()).days / 365.25, 1e-9)
    rows = []
    for share, kept in tier_masks(table["点数"].to_numpy(), table["date"].dt.year.to_numpy()).items():
        part = table[kept]
        days = part["date"].to_numpy()
        gain = day_mean_interval(part["上積み"].to_numpy(), days)
        value = day_ratio_interval(part["割安の払戻"].to_numpy(), part["割安の組"].to_numpy() * 100.0, days)
        bought = day_ratio_interval(part["払戻"].to_numpy(), part["投資"].to_numpy(), days)
        rows.append({
            "残す割合": share, "レース": len(part), "1年あたり": round(len(part) / span, 1), "点数の下の端": round(float(part["点数"].min()), 3),
            "上積み": round(gain["平均"], 4), "上積みの幅": f"{gain['90%の幅（下）']:.4f}〜{gain['90%の幅（上）']:.4f}",
            "割安の組": int(part["割安の組"].sum()), "割安の見込み": round(float(part["割安の見込み"].sum()), 1), "割安の的中": int(part["割安の的中"].sum()),
            "割安の回収率": round(value["比"], 3), "割安の幅": f"{value['90%の幅（下）']:.2f}〜{value['90%の幅（上）']:.2f}",
            "帯の買い目の見込みの回収率": round(float(part["見込みの払戻"].sum() / part["投資"].sum()), 3),
            "同（市場の数え方）": round(float(part["見込みの払戻（市場）"].sum() / part["投資"].sum()), 3),
            "帯の買い目の見込みの的中": round(float(part["見込みの的中"].sum()), 1), "帯の買い目の的中": int(part["的中"].sum()), "帯": int(part["帯"].sum()),
            "帯の買い目の回収率": round(bought["比"], 3), "買い目の幅": f"{bought['90%の幅（下）']:.2f}〜{bought['90%の幅（上）']:.2f}"})
    return rows


if __name__ == "__main__":
    main()
