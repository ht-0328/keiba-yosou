"""入口 H27（診断）: 5つの系統のモデルが別々の根拠で馬を評価しているか、誤りがどれだけ重なるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h27_independence.py

- 先に ``h27_family_variants.py`` を動かしておく（基本の列だけ・基本の列なし・半分ずつのモデル）。
- 表は、探す期間（2021〜2024年）と確かめる期間（2025年1月〜2026年9月）に分けて出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H27-系統の独立性.md``
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import BASE  # noqa: E402
from 帯狙いの検証2027.cycles.horse_bets import win_row  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, PERIODS, variant_horses, with_scores  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import FORWARD_YEARS  # noqa: E402

O_COLUMNS = [f"o_{family}" for family in FAMILIES]
_BASE_COLUMN = f"g_{BASE}"
_SHOWN = ("探す", "確かめる")
VALUE_LINE = 1.1


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    needed = G_COLUMNS + O_COLUMNS + [_BASE_COLUMN] + [f"{half}_{name}" for half in "ab" for name in (*FAMILIES, BASE)]
    frame = with_scores(complete_races(variant_horses(), ["q_final", *needed]), G_COLUMNS)
    old = frame[frame["date"].to_numpy() < EXTRA_FIRST].reset_index(drop=True)
    gains = _form_gains(old)
    text = ["# H27 5つの系統のモデルは、別々の根拠で馬を評価しているか（診断）", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for name in _SHOWN:
        part = frame[frame["period"] == name]
        text += [f"# 期間: {name}", "", "## (a) 倍率の対数の相関: 基本の列つきのモデル（今の形）", "", _correlations(part, [*G_COLUMNS, _BASE_COLUMN]), "",
                 "## (a) 倍率の対数の相関: 基本の列を入れない系統だけのモデル ＋ 基本の列だけのモデル", "", _correlations(part, [*O_COLUMNS, _BASE_COLUMN]), "",
                 "## (b) 系統を1つだけ使ったときの、レースごとの上積みの相関", "", _gain_correlations(gains, name), "",
                 "## (c) 重ねたときの上積みは、別々の上積みの和にどれだけ近いか（1 に近いほど別の情報）", "", pd.DataFrame(_additivity_rows(gains, name)).to_markdown(index=False), "",
                 "## (d) 半分ずつのデータで学んだ2組のモデル: 信号の割合と、誤りの相関", "", pd.DataFrame(_half_rows(part)).to_markdown(index=False), "",
                 pd.DataFrame(_error_rows(part)).to_markdown(index=False), "",
                 "## (e) 重ね方ごとの、市場との差（重みは前の年まで）", "", pd.DataFrame(_form_rows(gains, name)).to_markdown(index=False), "",
                 f"## E3: 基本の列を入れないモデルで数えた「上を向いた系統の数」ごと（重ねた確率 ÷ 市場 {VALUE_LINE} 以上の馬）", "",
                 pd.DataFrame(_own_count_rows(part[part["ratio"] >= VALUE_LINE])).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H27-系統の独立性.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _forms() -> dict[str, list[str]]:
    """重ね方の名前 → 重ねる列。"""
    forms = {"今の形（基本つき5つ）": G_COLUMNS, "基本なし5つ": O_COLUMNS, "基本なし5つ ＋ 基本だけ": [*O_COLUMNS, _BASE_COLUMN], "今の形 ＋ 基本だけ": [*G_COLUMNS, _BASE_COLUMN],
             "基本だけ": [_BASE_COLUMN]}
    forms.update({f"{family}（基本つき）だけ": [f"g_{family}"] for family in FAMILIES})
    forms.update({f"{family}（基本なし）だけ": [f"o_{family}"] for family in FAMILIES})
    forms.update({f"{one}＋{other}": [f"g_{one}", f"g_{other}"] for one, other in combinations(FAMILIES, 2)})
    return forms


def _form_gains(old: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """重ね方ごとの、レースごとの上積み（勝ち馬の対数の確率の、確定の市場との差）。"""
    market, won, race_ids, years = np.log(old["q_final"].to_numpy()), old["won"].to_numpy(), old["race_id"].to_numpy(), old["year"].to_numpy()
    tables = {}
    for name, columns in _forms().items():
        forward = forward_fit(np.column_stack([market, old[columns].to_numpy()]), won, race_ids, years, FORWARD_YEARS)
        tables[name] = race_table(old, forward.probability)
    return tables


def _keep(table: pd.DataFrame, period: str) -> np.ndarray:
    first, last = (pd.Timestamp(value) for value in PERIODS[period])
    return ((table["date"] >= first) & (table["date"] <= last)).to_numpy()


def _correlations(part: pd.DataFrame, columns: list[str]) -> str:
    return part[columns].corr().round(3).to_markdown()


def _gain_correlations(gains: dict[str, pd.DataFrame], period: str) -> str:
    table = pd.DataFrame({family: gains[f"{family}（基本つき）だけ"]["実際"].to_numpy()[_keep(gains[f"{family}（基本つき）だけ"], period)] for family in FAMILIES})
    return table.corr().round(3).to_markdown()


def _additivity_rows(gains: dict[str, pd.DataFrame], period: str) -> list[dict[str, object]]:
    single = {family: _mean(gains[f"{family}（基本つき）だけ"], period) for family in FAMILIES}
    rows = []
    for one, other in combinations(FAMILIES, 2):
        both = _mean(gains[f"{one}＋{other}"], period)
        rows.append({"組": f"{one}＋{other}", "片方ずつ": f"{single[one]:+.5f}・{single[other]:+.5f}", "重ねた上積み": round(both, 5),
                     "重ねた ÷ 和": round(both / (single[one] + single[other]), 2), "重ねた ÷ 大きいほう": round(both / max(single[one], single[other]), 2)})
    total = _mean(gains["今の形（基本つき5つ）"], period)
    rows.append({"組": "5つ全部", "片方ずつ": "・".join(f"{value:+.5f}" for value in single.values()), "重ねた上積み": round(total, 5),
                 "重ねた ÷ 和": round(total / sum(single.values()), 2), "重ねた ÷ 大きいほう": round(total / max(single.values()), 2)})
    return rows


def _mean(table: pd.DataFrame, period: str) -> float:
    return float(table["実際"].to_numpy()[_keep(table, period)].mean())


def _half_rows(part: pd.DataFrame) -> list[dict[str, object]]:
    """系統ごとの、2組のモデルの相関（= 半分のデータで学んだモデルの信号の割合）と、全部のデータのモデルに直した割合。"""
    rows = []
    for name in (*FAMILIES, BASE):
        one, other = part[f"a_{name}"].to_numpy(), part[f"b_{name}"].to_numpy()
        same = float(np.corrcoef(one, other)[0, 1])
        rows.append({"系統": name, "2組の相関（半分のモデルの信号の割合）": round(same, 3), "全部のデータのモデルに直した信号の割合": round(2 * same / (1 + same), 3),
                     "倍率の対数の散らばり（全部のモデル）": round(float(part[f"g_{name}"].std()), 4), "2組の差の散らばり": round(float((one - other).std()), 4)})
    return rows


def _error_rows(part: pd.DataFrame) -> list[dict[str, object]]:
    """2つの系統の相関を、同じ半分で学んだ組どうしと、別の半分で学んだ組どうしで比べる。差が、同じ学習データから来る誤りの重なり。"""
    rows = []
    for one, other in combinations((*FAMILIES, BASE), 2):
        same = np.mean([_corr(part, f"a_{one}", f"a_{other}"), _corr(part, f"b_{one}", f"b_{other}")])
        cross = np.mean([_corr(part, f"a_{one}", f"b_{other}"), _corr(part, f"b_{one}", f"a_{other}")])
        rows.append({"組": f"{one}×{other}", "同じ半分で学んだ組の相関": round(float(same), 3), "別の半分で学んだ組の相関": round(float(cross), 3),
                     "差（誤りの重なり）": round(float(same - cross), 3)})
    return rows


def _corr(part: pd.DataFrame, one: str, other: str) -> float:
    return float(np.corrcoef(part[one].to_numpy(), part[other].to_numpy())[0, 1])


def _form_rows(gains: dict[str, pd.DataFrame], period: str) -> list[dict[str, object]]:
    base = gains["今の形（基本つき5つ）"]
    keep = _keep(base, period)
    rows = []
    for name in ("今の形（基本つき5つ）", "基本なし5つ", "基本なし5つ ＋ 基本だけ", "今の形 ＋ 基本だけ", "基本だけ", *(f"{family}（基本つき）だけ" for family in FAMILIES),
                 *(f"{family}（基本なし）だけ" for family in FAMILIES)):
        table = gains[name]
        gain = day_mean_interval(table["実際"].to_numpy()[keep], table["date"].to_numpy()[keep])
        gap = day_mean_interval((table["実際"] - base["実際"]).to_numpy()[keep], table["date"].to_numpy()[keep])
        rows.append({"重ね方": name, "レース": gain["レース"], "市場との差": round(gain["平均"], 5), "90%の幅（下）": round(gain["90%の幅（下）"], 5),
                     "90%の幅（上）": round(gain["90%の幅（上）"], 5), "今の形との差": round(gap["平均"], 5), "差の片側のp": round(gap["片側のp"], 4)})
    return rows


def _own_count_rows(value: pd.DataFrame) -> list[dict[str, object]]:
    count = (value[O_COLUMNS].to_numpy() > 0).sum(axis=1)
    rows = [{"基本なしで上を向いた系統の数": number, **win_row(value[count == number])} for number in sorted(set(count)) if (count == number).sum() >= 100]
    both = (count == len(FAMILIES)) & (value["above"].to_numpy() == len(FAMILIES))
    rows.append({"基本なしで上を向いた系統の数": "5（基本つきでも5）", **win_row(value[both])})
    rows.append({"基本なしで上を向いた系統の数": "基本つきで5・基本なしで4以下", **win_row(value[(value["above"].to_numpy() == len(FAMILIES)) & (count < len(FAMILIES))])})
    return rows


if __name__ == "__main__":
    main()
