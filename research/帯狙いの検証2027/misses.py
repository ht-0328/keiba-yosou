"""入口⑦: 帯に届きえたレースの取りこぼしの分類と、3連単の着順ごとの予想の当たり方を書く。元DB は読まない。先に compare.py report を回しておく。

    uv run python research/帯狙いの検証2027/misses.py

帯に届きえたレース = 3連単の払戻が 100倍以上（1レースの上限 1万円を当たりの組に全部置けば 100万円に届く）。
買い方ごとに、買ったレース（``買ったレース.csv``。線と1日の上限を当てたあと）の買い目を作り直して、当たりの組と比べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/取りこぼしの分類.md``・``着順ごとの当たり方.md``。
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.blend_weights import BlendWeights  # noqa: E402
from 帯狙いの検証2027.analysis.candidate_builder import CandidateBuilder  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.miss_classifier import CATEGORIES, MissClassifier  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import CHECK_YEARS, DESIGN_YEARS, OBI_YEN, RACE_BUDGET_YEN, UNIT_YEN  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, EXACTA_PAYOUT, HORSES, LAST_YEAR, OUT, UPSET  # noqa: E402
from 帯狙いの検証2027.analysis.position_accuracy import PositionAccuracy  # noqa: E402
from 帯狙いの検証2027.analysis.race_table import RaceTable  # noqa: E402

#: 帯に届きえたレースの線（100円あたりの払戻）。1レースの上限を1つの組に置いて 100万円に届く払戻。
_REACHABLE_YEN = OBI_YEN * UNIT_YEN // RACE_BUDGET_YEN
_GROUPS = (("帯に届きえたレース（3連単 100倍以上）", _REACHABLE_YEN), ("百万馬券（100円で帯）", OBI_YEN))
_STRATEGIES = ("現", "注", "律", "甲", "市", "予", "合", "合2")


def main() -> None:
    weights, cache = BlendWeights(OUT / "重み.json"), ComboYearCache(COMBOS, CACHE)
    builder, classifier, accuracy = CandidateBuilder(RaceTable(HORSES, UPSET, EXACTA_PAYOUT)), MissClassifier(), PositionAccuracy()
    bought = pd.read_csv(OUT / "買ったレース.csv")
    keys = {(row.strategy, int(row.rid)): row.key for row in bought.itertuples()}
    counts: Counter = Counter()
    races, cells = [], []
    for year in range(weights.first_year(), LAST_YEAR + 1):
        combos = cache.load(year)
        sources = builder.sources(combos, weights.for_year(year))
        _count_misses(counts, combos, sources, builder, classifier, keys, _period(year))
        for source, chance in sources.items():
            races.append(accuracy.races(combos, chance).assign(期間=_period(year), 確率=source))
            cells.append(accuracy.cells(combos, chance).assign(期間=_period(year), 確率=source))
        print(year, flush=True)
    (OUT / "取りこぼしの分類.md").write_text(_miss_text(counts), encoding="utf-8", newline="\n")
    (OUT / "着順ごとの当たり方.md").write_text(_accuracy_text(pd.concat(races), pd.concat(cells)), encoding="utf-8", newline="\n")


def _period(year: int) -> str:
    return "線を決める期間" if year in DESIGN_YEARS else "固定して評価する期間" if year in CHECK_YEARS else "ほか"


def _count_misses(counts: Counter, combos, sources, builder: CandidateBuilder, classifier: MissClassifier, keys: dict, period: str) -> None:
    for at, rid in enumerate(combos.rids.tolist()):
        top = float(combos.payout[combos.race_slice(at)].max())
        if top < _REACHABLE_YEN or not builder.knows(rid):
            continue
        mine = {strategy: keys.get((strategy, rid)) for strategy in _STRATEGIES}
        bets = builder.race_bets(combos, at, rid, sources)[0] if any(mine.values()) else {}
        for strategy, key in mine.items():
            category = classifier.classify(combos, at, bets.get(key) if key else None)
            for group, line in _GROUPS:
                if top >= line:
                    counts[(period, group, strategy, category)] += 1


def _miss_text(counts: Counter) -> str:
    rows = []
    for period in ("線を決める期間", "固定して評価する期間"):
        for group, _ in _GROUPS:
            for strategy in _STRATEGIES:
                found = {category: counts[(period, group, strategy, category)] for category in CATEGORIES}
                rows.append({"期間": period, "レース": group, "買い方": strategy, "数": sum(found.values()), **found})
    table = pd.DataFrame(rows)
    return "\n".join([
        "# 帯に届きえたレースの取りこぼしの分類（確定オッズ。1レース 1万円・1日 2万円まで）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
        "買い方の名前は「買い方の比べ.md」と同じ。買ったレースは、線と1日の上限を当てたあとのもの。", "", table.to_markdown(index=False), ""])


def _accuracy_text(races: pd.DataFrame, cells: pd.DataFrame) -> str:
    races = races[races["期間"] != "ほか"].assign(logp=lambda frame: np.log(np.maximum(frame["p"], 1e-12)))
    summary = races.groupby(["期間", "着順", "確率"], sort=False).agg(
        レース=("p", "size"), 確率が1位の馬がその着順に来た=("rank", lambda rank: (rank == 1).mean()),
        確率の上位3頭に入っていた=("rank", lambda rank: (rank <= 3).mean()), 確率の上位5頭に入っていた=("rank", lambda rank: (rank <= 5).mean()),
        来た馬に付けていた確率の幾何平均=("logp", lambda logp: float(np.exp(logp.mean())))).round(4).reset_index()
    bands = cells[cells["期間"] != "ほか"].groupby(["期間", "着順", "確率", "確率の帯"], sort=False)[["馬", "付けた確率の合計", "来た数"]].sum().reset_index()
    bands["付けた確率の平均"] = (bands["付けた確率の合計"] / bands["馬"]).round(4)
    bands["実際に来た割合"] = (bands["来た数"] / bands["馬"]).round(4)
    bands["実際 ÷ 付けた確率"] = (bands["来た数"] / bands["付けた確率の合計"]).round(3)
    return "\n".join([
        "# 3連単の着順ごとの予想の当たり方（確定オッズ・学習に使っていない期間の予測）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
        "組の確率を馬ごとに足し上げた「その馬が k 着に来る確率」を、実際の k 着の馬と比べる。確率は 市（市場）・予（予想の Harville）・合（合わせた確率）。", "",
        "## 1. 着順ごとの当たり方", "", summary.to_markdown(index=False), "",
        "## 2. 確率どおりに来ているか（確率の帯ごと）", "", bands.drop(columns=["付けた確率の合計"]).to_markdown(index=False), ""])


if __name__ == "__main__":
    main()
