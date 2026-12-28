"""オッズを使わない能力の予想（a03 の出力）を、種類ごと・年ごとに比べる。市場（確定の単勝オッズ）とも比べる。

    uv run python "research/地方の予想の作り直し/analysis/a07_ability_eval.py"

- 勝つ確率: 点数をレースの中で合計 1 にそろえる。そろえ方の掛け目は、前の年のレースで決める（その年の答えを見ない）。
- 物差し: 勝ち馬に付けた確率の対数の平均（0 に近いほど良い）・Brier・Log loss・確率1位の馬の勝率／連対率／3着以内率・単勝と複勝の回収率。
- 市場: 確定の単勝オッズの逆数をレースの中で合計 1 にそろえたもの（買う時点では見えない。比べる物差しとして置く）。
出力は reports/地方の予想の作り直し/03-能力の予想の比べ.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import walk  # noqa: E402

YEARS = range(2020, 2027)


def load() -> tuple[pd.DataFrame, list[str]]:
    table = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "race_date", "year", "venue", "ran", "late_scratch", "finish", "win_odds", "popularity",
                                                       "win_payout", "place_payout"])
    families = []
    for path in sorted(common.DATA.glob("ability-*.parquet")):
        family = path.stem.split("-", 1)[1]
        table = table.merge(pd.read_parquet(path).rename(columns={"score": family}), on=["race_id", "horse_no"], how="left")
        families.append(family)
    table = table[table["ran"] & (table["year"] >= 2019) & (table["race_date"] < common.TEST_FROM)].copy()          # 最後の評価の期間は読まない
    table["won"] = (table["finish"] == 1).astype(int)
    table["top3"] = (table["finish"] <= 3).astype(int)
    # 勝ち馬がちょうど1頭のレースだけ（同着の1着・不成立を除く）
    winners = table.groupby("race_id")["won"].transform("sum")
    table = table[(winners == 1) & (table["win_odds"] > 0)].copy()
    table["market"] = 1.0 / table["win_odds"]
    return table, families


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def strength(table: pd.DataFrame, family: str) -> np.ndarray:
    """そろえる前の点数。確率を出す種類はロジット、順位学習はそのまま、市場は対数。"""
    if family == "market":
        return np.log(table["market"].to_numpy())
    if family == "lgb_rank":
        return table[family].to_numpy()
    if family in ("lgb_top3", "lgb_top2"):
        return logit(table[family].to_numpy())
    return np.log(np.clip(table[family].to_numpy(), 1e-6, 1))


def yearly_probability(table: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """年ごとに、前の年で決めた掛け目でそろえた勝つ確率。"""
    out = np.full(len(table), np.nan)
    years = table["year"].to_numpy()
    race = table["race_id"].to_numpy()
    won = table["won"].to_numpy()
    for year in YEARS:
        before, now = years == year - 1, years == year
        if not before.any() or not now.any():
            continue
        scale = walk.fit_scale(score[before], race[before], won[before])
        out[now] = walk.race_softmax(score[now], race[now], scale)
    return out


def row_of(name: str, part: pd.DataFrame, p: np.ndarray) -> list[object]:
    won = part["won"].to_numpy()
    brier, loss = walk.binary_scores(p, won)
    frame = part.assign(p=p)
    top = frame.loc[frame.groupby("race_id")["p"].idxmax()]
    return [name, f"{part['race_id'].nunique():,}", f"{walk.winner_log_likelihood(p, won):.4f}", f"{brier:.5f}", f"{loss:.5f}", common.pct((top["finish"] == 1).mean()),
            common.pct((top["finish"] <= 2).mean()), common.pct((top["finish"] <= 3).mean()), common.pct(top["win_payout"].sum() / (100 * len(top))),
            common.pct(top["place_payout"].sum() / (100 * len(top))), f"{top['popularity'].mean():.2f}"]


HEAD = ["予想", "レース", "勝ち馬の対数尤度", "Brier", "Log loss", "1位の勝率", "1位の連対率", "1位の3着以内率", "1位の単勝回収率", "1位の複勝回収率", "1位の平均人気"]


def main() -> None:
    common.lower_priority()
    table, families = load()
    probabilities = {family: yearly_probability(table, strength(table, family)) for family in [*families, "market"]}
    # 能力の予想どうしの平均（対数の平均をそろえ直す）
    if len(families) >= 2:
        mixed = np.mean([np.log(np.clip(probabilities[family], 1e-9, 1)) for family in families], axis=0)
        probabilities["能力の平均"] = yearly_probability(table, mixed)
    done = ~np.isnan(probabilities["market"])
    for p in probabilities.values():
        done &= ~np.isnan(p)
    part = table[done]
    out = ["# オッズを使わない能力の予想の比べ", "",
           "年 Y のレースは、Y より前の年だけで学んだ予想で当てている。市場（確定の単勝オッズ）は買う時点では見えないが、物差しとして並べる。", "",
           f"## 全体（{int(part['year'].min())}〜{int(part['year'].max())} 年）", "",
           common.table(HEAD, [row_of(name, part, p[done]) for name, p in probabilities.items()]), ""]
    best = max(families, key=lambda family: walk.winner_log_likelihood(probabilities[family][done], part["won"].to_numpy()))
    out += [f"## 年ごと（能力の予想でいちばん良かった {best}・能力の平均・市場）", ""]
    rows = []
    for year in sorted(part["year"].unique()):
        mask = (table["year"] == year).to_numpy() & done
        for name in (best, "能力の平均", "market"):
            if name in probabilities:
                rows.append([int(year)] + row_of(name, table[mask], probabilities[name][mask]))
    out += [common.table(["年", *HEAD], rows), ""]
    out += ["## 競馬場ごと（2024 年〜。能力の平均と市場）", ""]
    rows = []
    recent = (table["year"] >= 2024).to_numpy() & done
    for venue, group in table[recent].groupby("venue"):
        mask = recent & (table["venue"] == venue).to_numpy()
        for name in ("能力の平均", "market"):
            if name in probabilities:
                rows.append([venue] + row_of(name, table[mask], probabilities[name][mask]))
    out += [common.table(["競馬場", *HEAD], rows), ""]
    # 確率の当たり具合（能力の平均と市場）
    out += ["## 確率の当たり具合（2022 年〜）", ""]
    later = (table["year"] >= 2022).to_numpy() & done
    for name in ("能力の平均", best, "market"):
        if name not in probabilities:
            continue
        cal = walk.calibration_table(probabilities[name][later], table.loc[later, "won"].to_numpy(), [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0])
        out += [f"### {name}", "", common.table(["確率の帯", "頭数", "予想の平均", "実際の勝率"],
                                                [[str(r.band), f"{r.頭数:,}", common.pct(r.予想の平均), common.pct(r.実際の率)] for r in cal.itertuples()]), ""]
    # 能力を市場に足すと良くなるか（前の年で重みを決める）
    out += ["## 市場に能力を足すと良くなるか", "",
            "勝つ確率 = 市場の確率^(1−w) × 能力の確率^w をそろえ直したもの。w は前の年で決める（確定オッズが分かっている場合の話。上限の目安）。", ""]
    ability = "能力の平均" if "能力の平均" in probabilities else best
    rows = []
    years = table["year"].to_numpy()
    race = table["race_id"].to_numpy()
    won = table["won"].to_numpy()
    log_market, log_ability = np.log(np.clip(probabilities["market"], 1e-9, 1)), np.log(np.clip(probabilities[ability], 1e-9, 1))
    for year in sorted(part["year"].unique()):
        before, now = (years == year - 1) & done, (years == year) & done
        if not before.any():
            continue
        weights = np.linspace(0, 0.6, 13)
        scores = [walk.winner_log_likelihood(walk.race_softmax((1 - w) * log_market[before] + w * log_ability[before], race[before]), won[before]) for w in weights]
        w = float(weights[int(np.argmax(scores))])
        mixed = walk.race_softmax((1 - w) * log_market[now] + w * log_ability[now], race[now])
        rows.append([int(year), f"{w:.2f}", f"{walk.winner_log_likelihood(probabilities['market'][now], won[now]):.4f}", f"{walk.winner_log_likelihood(mixed, won[now]):.4f}"])
    out += [common.table(["年", "能力の重み w", "市場だけの対数尤度", "市場＋能力の対数尤度"], rows), ""]
    (common.REPORTS / "03-能力の予想の比べ.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
