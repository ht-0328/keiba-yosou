"""入口 H29: 1着を当てる力と、2着・3着を当てる力を分けて測る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h29_finish_stages.py

- 段 = 1着（全馬から）・2着（勝ち馬を除いた残りから）・3着（2頭を除いた残りから）。基準は、段ごとに確定の単勝の対数へ指数を当てはめたもの。
- 点数は2種類: 1着の読み違いを学んだ系統のモデル（g_）と、3着以内の読み違いを学んだ系統のモデル（t_）。重みは当てる年より前の年だけで決める。
- 先に ``h27_family_variants.py`` を動かしておく。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H29-着順別の評価.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, PERIODS, variant_horses, with_scores  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import FORWARD_YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.stage_rows import STAGES, stage_frame, winner_gain  # noqa: E402

T_COLUMNS = [f"t_{family}" for family in FAMILIES]
VALUE_LINE = 1.1
_FORMS = {"1着用の点数": G_COLUMNS, "3着以内用の点数": T_COLUMNS, "両方": G_COLUMNS + T_COLUMNS,
          **{f"1着用・{family}だけ": [f"g_{family}"] for family in FAMILIES}, **{f"3着以内用・{family}だけ": [f"t_{family}"] for family in FAMILIES}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = with_scores(complete_races(variant_horses(), ["q_final", *G_COLUMNS, *T_COLUMNS]), G_COLUMNS)
    old = frame[frame["date"].to_numpy() < EXTRA_FIRST].reset_index(drop=True)
    gains = {stage: _stage_gains(stage_frame(old, place)) for stage, place in STAGES.items()}
    text = ["# H29 着順別の評価（1着を当てる力と、2着・3着を当てる力）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 1. 主な指標（確かめる期間。2着の段と3着の段の合計。レースごと）", "", pd.DataFrame(_primary_rows(gains)).to_markdown(index=False), "",
            "## 2. 段ごと・形ごとの、基準（その段で確定の単勝に指数を当てはめたもの）との差", "", pd.DataFrame(_stage_rows(gains)).to_markdown(index=False), "",
            "## 3. 段ごとの重み（2026年に当てた重み。先頭は市場の指数）", "", pd.DataFrame(_weight_rows(gains)).to_markdown(index=False), ""]
    for name in PERIODS:
        part = frame[frame["period"] == name]
        text += [f"## 4. {name}: 重ねた確率 ÷ 市場 が {VALUE_LINE} 以上の馬の、1着と2〜3着（上を向いた系統の数ごと）", "",
                 pd.DataFrame(_position_rows(part[part["ratio"] >= VALUE_LINE])).to_markdown(index=False), "",
                 f"## 5. {name}: レースでいちばん上の馬（点数の高い馬と、市場の1番人気）", "", pd.DataFrame(_top_rows(part)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H29-着順別の評価.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _stage_gains(part: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """形の名前 → レースごとの上積み（基準との差）。``attrs["weights"]`` に最後の年の重み。"""
    market, won, race_ids, years = np.log(part["q_final"].to_numpy()), part["won"].to_numpy(), part["race_id"].to_numpy(), part["year"].to_numpy()
    baseline = forward_fit(market[:, None], won, race_ids, years, FORWARD_YEARS)
    tables = {}
    for name, columns in _FORMS.items():
        forward = forward_fit(np.column_stack([market, part[columns].to_numpy()]), won, race_ids, years, FORWARD_YEARS)
        tables[name] = winner_gain(part, forward.probability, baseline.probability)
        tables[name].attrs["weights"] = np.round(forward.weights[FORWARD_YEARS[-1]], 3).tolist()
    tables["基準の指数"] = pd.DataFrame({"年": list(baseline.weights), "指数": [round(float(values[0]), 3) for values in baseline.weights.values()]})
    return tables


def _in_period(table: pd.DataFrame, name: str) -> np.ndarray:
    first, last = (pd.Timestamp(value) for value in PERIODS[name])
    return ((table["date"] >= first) & (table["date"] <= last)).to_numpy()


def _primary_rows(gains: dict[str, dict[str, pd.DataFrame]]) -> list[dict[str, object]]:
    """(a) 1着用の点数の、2着・3着の段の上積みの合計。(b) 両方の形の、1着用だけの形との差の合計。期間ごと。"""
    rows = []
    for period in ("探す", "確かめる"):
        for label, form, against in (("(a) 1着用の点数（基準との差）", "1着用の点数", None), ("(b) 3着以内用を足す（1着用だけとの差）", "両方", "1着用の点数"),
                                     ("参考: 3着以内用の点数だけ（基準との差）", "3着以内用の点数", None)):
            total = _sum_stages(gains, form, against)
            keep = _in_period(total, period)
            interval = day_mean_interval(total["gain"].to_numpy()[keep], total["date"].to_numpy()[keep])
            rows.append({"期間": period, "指標": label, **{key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}})
    return rows


def _sum_stages(gains: dict[str, dict[str, pd.DataFrame]], form: str, against: str | None) -> pd.DataFrame:
    """2着の段と3着の段の上積みを、レースごとに足す。``against`` があれば、その形との差にする。"""
    parts = []
    for stage in ("2着", "3着"):
        table = gains[stage][form].copy()
        if against is not None:
            table["gain"] = table["gain"].to_numpy() - gains[stage][against]["gain"].to_numpy()
        parts.append(table)
    return pd.concat(parts).groupby("race_id", sort=False).agg(date=("date", "first"), gain=("gain", "sum")).reset_index()


def _stage_rows(gains: dict[str, dict[str, pd.DataFrame]]) -> list[dict[str, object]]:
    rows = []
    for period in ("探す", "確かめる"):
        for form in _FORMS:
            row: dict[str, object] = {"期間": period, "形": form}
            for stage in STAGES:
                table = gains[stage][form]
                keep = _in_period(table, period)
                interval = day_mean_interval(table["gain"].to_numpy()[keep], table["date"].to_numpy()[keep])
                row[stage] = f"{interval['平均']:+.5f}（{interval['90%の幅（下）']:+.5f}〜{interval['90%の幅（上）']:+.5f}）"
            rows.append(row)
    return rows


def _weight_rows(gains: dict[str, dict[str, pd.DataFrame]]) -> list[dict[str, object]]:
    rows = []
    for stage in STAGES:
        rows.append({"段": stage, "基準の指数（年ごと）": str(gains[stage]["基準の指数"]["指数"].tolist()), "1着用の点数": str(gains[stage]["1着用の点数"].attrs["weights"]),
                     "3着以内用の点数": str(gains[stage]["3着以内用の点数"].attrs["weights"])})
    return rows


def _position_rows(value: pd.DataFrame) -> list[dict[str, object]]:
    """一致の数ごとの、1着の数と 2〜3着の数を、市場の見込み（1着は確定の単勝・2〜3着は Harville の3着以内 − 1着）と比べる。"""
    known = value[value["top3_final"].notna()]
    rows = []
    for count in sorted(set(known["above"])):
        part = known[known["above"] == count]
        if len(part) < 100:
            continue
        days = part["date"].to_numpy()
        first = day_ratio_interval(part["won"].to_numpy(dtype=float), part["q_final"].to_numpy(), days)
        minor = day_ratio_interval((part["placed"] & ~part["won"]).to_numpy(dtype=float), (part["top3_final"] - part["q_final"]).to_numpy(), days)
        rows.append({"上を向いた系統の数": count, "頭": len(part), "1着": int(part["won"].sum()), "1着 ÷ 市場": _spread(first),
                     "2〜3着": int((part["placed"] & ~part["won"]).sum()), "2〜3着 ÷ 市場": _spread(minor)})
    return rows


def _top_rows(part: pd.DataFrame) -> list[dict[str, object]]:
    """レースごとに、点数（e）がいちばん高い馬・重ねた確率がいちばん高い馬・市場の1番人気の、1着・2着・3着の割合。"""
    rows = []
    for name, column in (("点数がいちばん高い馬", "e"), ("重ねた確率がいちばん高い馬", "p"), ("市場の1番人気", "q_final")):
        top = part.loc[part.groupby("race_id", sort=False)[column].idxmax()]
        rank = top["rank"].to_numpy(dtype=float)
        rows.append({"選び方": name, "レース": len(top), "1着の割合": round(float((rank == 1).mean()), 4), "市場の見込み（1着）": round(float(top["q_final"].mean()), 4),
                     "2着の割合": round(float((rank == 2).mean()), 4), "3着の割合": round(float((rank == 3).mean()), 4),
                     "3着以内の割合": round(float((rank <= 3).mean()), 4), "市場の見込み（3着以内）": round(float(top["top3_final"].mean()), 4),
                     "単勝の回収率": round(float(np.where(top["won"], top["final_odds"], 0.0).mean()), 3), "複勝の回収率": round(float(top["place_pay"].mean() / 100.0), 3)})
    return rows


def _spread(interval: dict[str, float]) -> str:
    return f"{interval['比']:.3f}（{interval['90%の幅（下）']:.3f}〜{interval['90%の幅（上）']:.3f}）"


if __name__ == "__main__":
    main()
