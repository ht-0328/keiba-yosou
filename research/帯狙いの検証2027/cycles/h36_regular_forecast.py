"""入口 H36: 重ねた点数を、今の予想（発走前のオッズで作り直した予想の1着の確率）に足すと、通常予想の当たり方と回収率が良くなるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h36_regular_forecast.py

- 今の予想 = 研究「発走前のオッズで学び直す」の、学習に使っていない期間を発走前のオッズで予測した1着の確率（2025年9月〜2026年12月13日）。
- 確率 ∝ 予想の1着の確率^a × exp(b × 点数)。重みは 2025年9月〜12月で決め、2026年1月〜9月に当てる。10月〜12月13日は参考。
- 帯狙いとは別の仮想運用として数える（本番の通知・買い目は変えない）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H36-通常予想への還元.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, HORSES, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import refresh_market  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import MULTIPLIERS  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.relearned_model_horses import RelearnedModelHorses  # noqa: E402

_FOLDER = REPORTS / "発走前のオッズで学び直す"
#: 期間の名前 →（最初の日, 最後の日）。重みは「決める」で決め、「当てる」で主な指標を数える。
_SPANS = {"決める": ("2025-09-01", "2025-12-31"), "当てる": ("2026-01-01", "2026-09-30"), "参考": ("2026-10-01", "2026-12-13")}
#: 形の名前 → 足す点数の列。
#: 1着の段の点数を足した形の名前（H52・H54 が通常予想の確率として使う）。
STAGE_FORM = "＋ 1着の段の点数（3着以内用も入れた点数）"
FORMS = {"予想だけ（指数を当てはめる）": [], "＋ 重ねた点数（登録した形）": ["e_stack"], STAGE_FORM: ["s1"]}
_VALUE_LINE = 1.0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = regular_horses()
    probabilities, weights = form_probabilities(frame)
    text = ["# H36 重ねた点数を通常予想に足す", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"決めた重み（予想の指数・点数）: { {name: [round(float(value), 3) for value in values] for name, values in weights.items()} }", ""]
    for span in ("当てる", "参考"):
        keep = in_span(frame, span)
        part = frame[keep].reset_index(drop=True)
        chosen = {name: values[keep] for name, values in probabilities.items()}
        text += [f"# 期間: {span}（{_SPANS[span][0]}〜{_SPANS[span][1]}・{part['race_id'].nunique()}レース）", "",
                 "## 勝ち馬の対数の確率（予想そのままとの差。レースごと）", "", pd.DataFrame(_gain_rows(part, chosen)).to_markdown(index=False), "",
                 "## いちばん確率の高い馬（◎ に当たる）の的中率と単勝の回収率（確定の払戻）", "", pd.DataFrame(_top_rows(part, chosen)).to_markdown(index=False), "",
                 f"## 発走前の単勝オッズで期待値（確率 × オッズ）{_VALUE_LINE} 以上と見た馬の単勝（確定の払戻）", "", pd.DataFrame(_value_rows(part, chosen)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H36-通常予想への還元.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def form_probabilities(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """形の名前 → 馬ごとの1着の確率（全部の行）と、形の名前 → 「決める」期間で決めた重み。"""
    fit = in_span(frame, "決める")
    probabilities = {"予想そのまま": frame["model"].to_numpy()}
    weights = {}
    for name, columns in FORMS.items():
        features = np.column_stack([np.log(frame["model"].to_numpy()), *[frame[column].to_numpy() for column in columns]])
        weights[name] = ConditionalLogit().fit(features[fit], frame["won"].to_numpy()[fit], race_starts(frame["race_id"].to_numpy()[fit]), np.append(1.0, np.zeros(len(columns))))
        probabilities[name] = ConditionalLogit.probability(features, weights[name], race_starts(frame["race_id"].to_numpy()))
    return probabilities, weights


def regular_horses() -> pd.DataFrame:
    """今の予想（レースで合計 1 にそろえた1着の確率 model）・点数・勝ち負け・発走前と確定の単勝オッズ。全部そろったレースだけ。"""
    model = RelearnedModelHorses(_FOLDER / "印の成績の予測", LATE, HORSES, _FOLDER, "発走前").horses()
    model["race_id"] = model["race_id"].astype(str)
    base = refresh_market(pd.read_parquet(CACHE / MULTIPLIERS, columns=["race_id", "date", "no"]))[["race_id", "date", "no", "won", "final_odds", "q_final"]]
    frame = base.merge(model[["race_id", "no", "model_win", "win10"]], on=["race_id", "no"], how="left").merge(stage_scores().drop(columns=["date"]), on=["race_id", "no"], how="left")
    frame = complete_races(frame, ["q_final", "model_win", "win10", "e_stack", "s1"])
    frame["model"] = frame["model_win"] / frame.groupby("race_id", sort=False)["model_win"].transform("sum")
    return frame


def in_span(frame: pd.DataFrame, name: str) -> np.ndarray:
    """``frame`` の行が、期間 ``name``（決める・当てる・参考）に入るか。"""
    first, last = (pd.Timestamp(value) for value in _SPANS[name])
    return ((frame["date"] >= first) & (frame["date"] <= last)).to_numpy()


def _gain_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    won, days = part["won"].to_numpy(), part["date"].to_numpy()[part["won"].to_numpy()]
    base = np.log(chosen["予想そのまま"][won])
    market = np.log(part["q_final"].to_numpy()[won])
    rows = [{"形": "（参考）確定の単勝の市場", **_rounded(day_mean_interval(market - base, days))}]
    for name, probability in chosen.items():
        if name != "予想そのまま":
            rows.append({"形": name, **_rounded(day_mean_interval(np.log(probability[won]) - base, days))})
    return rows


def _top_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    for name, probability in {**chosen, "（参考）確定の1番人気": part["q_final"].to_numpy()}.items():
        top = part.loc[pd.Series(probability).groupby(part["race_id"].to_numpy(), sort=False).idxmax().to_numpy()]
        back = day_ratio_interval(np.where(top["won"], top["final_odds"], 0.0), np.ones(len(top)), top["date"].to_numpy())
        rows.append({"形": name, "レース": len(top), "的中率": round(float(top["won"].mean()), 4), "単勝の回収率": round(back["比"], 3),
                     "90%の幅（下）": round(back["90%の幅（下）"], 3), "90%の幅（上）": round(back["90%の幅（上）"], 3)})
    return rows


def _value_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    for name, probability in chosen.items():
        picked = part[probability * part["win10"].to_numpy() >= _VALUE_LINE]
        back = day_ratio_interval(np.where(picked["won"], picked["final_odds"], 0.0), np.ones(len(picked)), picked["date"].to_numpy())
        rows.append({"形": name, "頭": len(picked), "的中": int(picked["won"].sum()), "回収率": round(back["比"], 3), "90%の幅（下）": round(back["90%の幅（下）"], 3),
                     "90%の幅（上）": round(back["90%の幅（上）"], 3), "確定 ÷ 発走前 のオッズの平均": round(float((picked["final_odds"] / picked["win10"]).mean()), 3)})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
