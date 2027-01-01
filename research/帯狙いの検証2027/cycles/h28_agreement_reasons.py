"""入口 H28: 系統が5つとも上を向いた馬がよく当たる理由を、別の説明を1つずつ確かめて切り分ける。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h28_agreement_reasons.py

- 主な指標: [確定の単勝・5つの系統の倍率] に「上を向いた系統の数」を足すと、勝ち馬の対数の確率が上がるか（重みは前の年まで）。
- 別の説明: E1 オッズの帯・E2 点数の大きさ・E4 1つの系統・E5 条件の偏り・E6 締め切り前の票の動き・E8 3着以内。
  （E3 基本の列・E7 材料ごとの寄与は、下ごしらえの要る ``h28b_agreement_sources.py``。）
- 表は、探す期間（2021〜2024年）・確かめる期間（2025年1月〜2026年9月）・1回見た期間（2026年10月〜12月13日）に分けて出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H28-一致した馬の優位の理由.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.horse_bets import BAND_NAMES, band_return, odds_band, place_row, win_row  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, PERIODS, stacked_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import FORWARD_YEARS  # noqa: E402

#: 買う馬の線（重ねた確率 ÷ 市場）と、点数の帯の境目。
VALUE_LINE = 1.1
_SCORE_EDGES = (-np.inf, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, np.inf)
_SHORT = REPORTS / "発走前のオッズで学び直す" / "tables" / "発走前.pkl"
_SNAPSHOT_RACES = REPORTS / "発走前のオッズで学び直す" / "断面のあるレース.csv"
_CLASSES = {0.0: "新馬", 2.0: "未勝利", 3.0: "1勝", 4.0: "2勝", 5.0: "3勝"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = stacked_horses()
    frame["baseline"] = np.nan
    for name in PERIODS:
        part = frame["period"] == name
        frame.loc[part, "baseline"] = band_return(frame[part])
    text = ["# H28 系統が5つとも上を向いた馬がよく当たる理由", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 1. 主な指標: 一致の数を足すと、勝ち馬の対数の確率が上がるか（重みは前の年まで。レースごとの差）", "",
            pd.DataFrame(_primary_rows(frame)).to_markdown(index=False), ""]
    for name in PERIODS:
        part = frame[frame["period"] == name]
        value = part[part["ratio"] >= VALUE_LINE]
        agreed = value[value["above"] == len(FAMILIES)]
        text += [f"# 期間: {name}（{PERIODS[name][0]}〜{PERIODS[name][1]}・{part['race_id'].nunique()}レース）", "",
                 f"## 2. 重ねた確率 ÷ 市場 が {VALUE_LINE} 以上の馬を、上を向いた系統の数ごと（E1: 同じオッズの帯の馬との差）", "",
                 _table(value, value["above"].to_numpy(), "上を向いた系統の数"), "",
                 "## 3. そのうち5つ一致の馬を、確定の単勝オッズの帯ごと（E1）", "",
                 _table(agreed, np.asarray(BAND_NAMES, dtype=object)[odds_band(agreed["final_odds"].to_numpy())], "オッズの帯", order=BAND_NAMES), "",
                 "## 4. 点数の帯をそろえて、一致の数で比べる（全部の馬。E2）", "", pd.DataFrame(_score_rows(part)).to_markdown(index=False), "",
                 "## 5. 1つの系統を抜いて見る（E4。線以上の馬）", "", pd.DataFrame(_leave_one_rows(value)).to_markdown(index=False), "",
                 "## 6. 5つ一致の馬を、条件ごと（E5）", "", pd.DataFrame(_condition_rows(agreed)).to_markdown(index=False), "",
                 "## 7. 複勝（E8。線以上の馬を、上を向いた系統の数ごと）", "", pd.DataFrame(_place_rows(value)).to_markdown(index=False), ""]
    text += ["# 締め切り前の票の動き（E6。発走前の断面のあるレース）", "", pd.DataFrame(_drift_rows(frame)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H28-一致した馬の優位の理由.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _primary_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    """形ごとの、市場との差と、5つの倍率だけの形との差（期間ごと）。重みは当てる年より前の年だけで決める。"""
    old = frame[frame["date"].to_numpy() < EXTRA_FIRST].reset_index(drop=True)
    above = old["above"].to_numpy(dtype=float)
    lowest = old[G_COLUMNS].to_numpy().min(axis=1)
    extras = {"5つの倍率だけ": None, "＋ 上を向いた系統の数（登録した形）": above - 2.5, "＋ 5つ全部が上か": (above == len(FAMILIES)).astype(float),
              "＋ いちばん低い系統の倍率": lowest}
    market = np.log(old["q_final"].to_numpy())
    tables = {}
    for name, extra in extras.items():
        columns = [market, old[G_COLUMNS].to_numpy()] + ([] if extra is None else [extra])
        forward = forward_fit(np.column_stack(columns), old["won"].to_numpy(), old["race_id"].to_numpy(), old["year"].to_numpy(), FORWARD_YEARS)
        tables[name] = race_table(old, forward.probability)
        tables[name].attrs["weights"] = {year: np.round(values, 3).tolist() for year, values in forward.weights.items()}
    rows = []
    base = tables["5つの倍率だけ"]
    for period in ("探す", "確かめる"):
        first, last = (pd.Timestamp(value) for value in PERIODS[period])
        keep = ((base["date"] >= first) & (base["date"] <= last)).to_numpy()
        for name, table in tables.items():
            gain = day_mean_interval(table["実際"].to_numpy()[keep], table["date"].to_numpy()[keep])
            gap = day_mean_interval((table["実際"] - base["実際"]).to_numpy()[keep], table["date"].to_numpy()[keep])
            rows.append({"期間": period, "形": name, "レース": gain["レース"], "市場との差": round(gain["平均"], 5), "5つの倍率だけとの差": round(gap["平均"], 5),
                         "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 4),
                         "足した項の重み（年ごと）": "" if name == "5つの倍率だけ" else str([values[-1] for values in table.attrs["weights"].values()])})
    return rows


def _table(chosen: pd.DataFrame, keys: np.ndarray, label: str, order: tuple[str, ...] | None = None) -> str:
    """``keys`` ごとの単勝の成績の表（文字）。"""
    rows = []
    for key in (order if order is not None else sorted(set(keys))):
        part = chosen[keys == key]
        if len(part):
            rows.append({label: key, **win_row(part)})
    return pd.DataFrame(rows).to_markdown(index=False) if rows else "（該当なし）"


def _score_rows(part: pd.DataFrame) -> list[dict[str, object]]:
    """点数の帯 × 一致の数（5・4・3以下）ごとの、実際の倍率（的中 ÷ 市場の見込み）と見込みの倍率（点数の見込み ÷ 市場の見込み）。"""
    band = np.searchsorted(np.asarray(_SCORE_EDGES[1:-1]), part["e"].to_numpy(), side="right")
    group = np.where(part["above"] == len(FAMILIES), "5つ", np.where(part["above"] == len(FAMILIES) - 1, "4つ", "3つ以下"))
    rows = []
    for index in range(len(_SCORE_EDGES) - 1):
        for name in ("5つ", "4つ", "3つ以下"):
            chosen = part[(band == index) & (group == name)]
            if len(chosen) < 200:
                continue
            market = float(chosen["q_final"].sum())
            rows.append({"点数の帯": f"{_SCORE_EDGES[index]}〜{_SCORE_EDGES[index + 1]}", "上を向いた系統": name, "頭": len(chosen), "的中": int(chosen["won"].sum()),
                         "見込みの倍率": round(float(chosen["p"].sum()) / market, 3), "実際の倍率": round(float(chosen["won"].sum()) / market, 3),
                         "回収率": round(float(np.where(chosen["won"], chosen["final_odds"], 0.0).mean()), 3)})
    return rows


def _leave_one_rows(value: pd.DataFrame) -> list[dict[str, object]]:
    """5つ全部が上の馬と、1つの系統だけが下で残りの4つが上の馬。"""
    up = value[G_COLUMNS].to_numpy() > 0
    rows = [{"組": "5つ全部が上", **win_row(value[up.all(axis=1)])}]
    for index, family in enumerate(FAMILIES):
        others = np.delete(up, index, axis=1).all(axis=1)
        rows.append({"組": f"{family} だけ下・残りの4つは上", **win_row(value[others & ~up[:, index]])})
    for index, family in enumerate(FAMILIES):
        rows.append({"組": f"{family} が上（ほかは問わない）", **win_row(value[up[:, index]])})
        rows.append({"組": f"{family} が下（ほかは問わない）", **win_row(value[~up[:, index]])})
    return rows


def _condition_rows(agreed: pd.DataFrame) -> list[dict[str, object]]:
    """5つ一致の馬を、年・クラス・芝ダ・頭数・人気ごと。"""
    size, rank = agreed["出走頭数"].to_numpy(dtype=float), agreed["popularity"].to_numpy(dtype=float)
    keys = {
        "年": agreed["year"].astype(str).to_numpy(),
        "クラス": agreed["class_order"].astype(float).map(_CLASSES).fillna("オープン・重賞").to_numpy(),
        "芝ダ": agreed["芝ダ"].astype(str).to_numpy(),
        "頭数": np.where(size <= 10, "10頭以下", np.where(size <= 14, "11〜14頭", "15頭以上")),
        "人気": np.where(rank <= 1, "1番人気", np.where(rank <= 3, "2〜3番人気", np.where(rank <= 6, "4〜6番人気", np.where(rank <= 9, "7〜9番人気", "10番人気以下")))),
    }
    rows = []
    for label, values in keys.items():
        for key in sorted(set(values)):
            rows.append({"切り口": label, "値": key, **win_row(agreed[values == key])})
    return rows


def _place_rows(value: pd.DataFrame) -> list[dict[str, object]]:
    known = value[value["top3_final"].notna()]
    return [{"上を向いた系統の数": count, **place_row(known[known["above"] == count])} for count in sorted(set(known["above"]))]


def _drift_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    """発走前（10分前までの断面）の単勝オッズから確定までの動き（確定 ÷ 発走前 の対数の平均。正なら、締め切りまでに売られた）。"""
    short = pd.read_pickle(_SHORT)
    before = pd.DataFrame({"race_id": short.ids["レースID"].to_numpy(), "no": short.ids["馬番"].to_numpy(), "pre_odds": short.features["単勝オッズ"].to_numpy(dtype=float)})
    races = set(pd.read_csv(_SNAPSHOT_RACES)["race_id"].astype(str))
    joined = frame.merge(before[before["race_id"].isin(races)], on=["race_id", "no"], how="inner")
    joined = joined[(joined["pre_odds"] > 0) & (joined["period"] != "")]
    joined["move"] = np.log(joined["final_odds"] / joined["pre_odds"])
    value = joined["ratio"] >= VALUE_LINE
    groups = {"全部の馬": np.ones(len(joined), dtype=bool), "線以上・5つ一致": value & (joined["above"] == 5), "線以上・4つ": value & (joined["above"] == 4),
              "線以上・3つ以下": value & (joined["above"] <= 3), "線未満": ~value}
    rows = []
    band = odds_band(joined["final_odds"].to_numpy())
    by_band = joined["move"].groupby(band).mean()
    joined["band_move"] = by_band.reindex(band).to_numpy()
    for name, mask in groups.items():
        part = joined[mask.to_numpy() if hasattr(mask, "to_numpy") else mask]
        gap = day_mean_interval((part["move"] - part["band_move"]).to_numpy(), part["date"].to_numpy())
        rows.append({"組": name, "頭": len(part), "確定 ÷ 発走前 の対数の平均": round(float(part["move"].mean()), 4), "同じオッズの帯の馬との差": round(gap["平均"], 4),
                     "90%の幅（下）": round(gap["90%の幅（下）"], 4), "90%の幅（上）": round(gap["90%の幅（上）"], 4),
                     "発走前のオッズで買えたとしたときの回収率": round(float(np.where(part["won"], part["pre_odds"], 0.0).mean()), 3),
                     "確定の回収率": round(float(np.where(part["won"], part["final_odds"], 0.0).mean()), 3)})
    return rows


if __name__ == "__main__":
    main()
