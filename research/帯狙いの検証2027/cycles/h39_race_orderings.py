"""入口 H39: 勝負レースを、見込みの回収率の大きさでなく、年ごとのずれを受けにくい量で並べると見分けられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h39_race_orderings.py

- 先に ``h38_stable_scores.py`` を動かしておく（H37 の形の、レースごとの表）。3連単の形と値は H37 のまま。
- 並べ方の候補は5つ。どれも、年ごとの順位（その年のレースの中での百分位）に直してから上位を取る（年によって点数の大きさが違うため）。
- 探す期間で主な指標（上位 10% のレースと残りの、3連単の上積みの差）がいちばん大きい並べ方を1つ選び、確かめる期間で数える。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H39-勝負レースを別の量で並べる.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import main_row, tier_summary  # noqa: E402
from 帯狙いの検証2027.cycles.h33_axis_first import AXIS_LINE  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import in_period, stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.h38_stable_scores import race_tables  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import stacked_horses  # noqa: E402

_FORM = "そろえない（H37）"
#: 並べ方の候補（レースの表の列の名前）。
CANDIDATES = ("いちばん高い s1", "s1 の散らばり", "軸の馬の比のいちばん高い値", "割安の組", "割安の見込み")
#: 比べるために並べる、H32 の並べ方（帯の買い目の見込みの回収率）。候補には入れない。
_BASELINE = "点数"
_SEARCH, _CONFIRM = "探す", "確かめる"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    table = ordered_races()
    rows = {period: {name: main_row(_label(name), ranked(in_period(table, period), name)) for name in (*CANDIDATES, _BASELINE)} for period in (_SEARCH, _CONFIRM)}
    chosen = max(CANDIDATES, key=lambda name: rows[_SEARCH][name]["差"])
    text = ["# H39 勝負レースを、年ごとのずれを受けにくい量で並べる", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"探す期間で主な指標がいちばん大きい並べ方: **{chosen}**（これを確かめる期間の主な指標にする）", ""]
    for period in (_SEARCH, _CONFIRM):
        text += [f"# 期間: {period}", "", "## 並べ方ごとの、上位 10% のレース（年ごとの順位）と残りの、3連単の上積みの差", "",
                 pd.DataFrame(list(rows[period].values())).to_markdown(index=False), "",
                 f"## {chosen}: 高い順に絞った段ごと（点数の下の端は、年ごとの順位）", "", pd.DataFrame(tier_summary(ranked(in_period(table, period), chosen))).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H39-勝負レースを別の量で並べる.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def ordered_races() -> pd.DataFrame:
    """H37 の形のレースごとの表に、並べ方の候補の列を足したもの。"""
    table = race_tables(_FORM)
    table["rid"] = table["rid"].astype(str)
    scores = stage_scores()
    by_race = scores.assign(race_id=scores["race_id"].astype(str)).groupby("race_id")["s1"]
    horses = stacked_horses()
    horses = horses[horses["p"].notna()]
    axis = horses["ratio"].where((horses["above"] >= len(FAMILIES)) & (horses["ratio"] >= AXIS_LINE), 0.0)
    extra = pd.DataFrame({CANDIDATES[0]: by_race.max(), CANDIDATES[1]: by_race.std()}).join(
        axis.groupby(horses["race_id"].astype(str)).max().rename(CANDIDATES[2]), how="inner")
    return table.merge(extra, left_on="rid", right_index=True, how="inner").reset_index(drop=True)


def ranked(part: pd.DataFrame, name: str) -> pd.DataFrame:
    """``name`` の列を、年ごとの順位（百分位。同じ値は平均の順位）に直して、並べる点数（列 ``点数``）に入れる。"""
    return part.assign(点数=part.groupby(part["date"].dt.year)[name].rank(pct=True).to_numpy())


def _label(name: str) -> str:
    return "（比べる）帯の買い目の見込みの回収率（H32 の並べ方）" if name == _BASELINE else name


if __name__ == "__main__":
    main()
