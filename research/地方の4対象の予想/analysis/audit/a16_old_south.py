"""南関東の決めた方式を、古い断面（old_odds.VERSIONS）に当てた買い目を作る。学んだ中身は 14 分前のまま、当てる断面だけを替える。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a16_old_south.py"            # 主
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a16_old_south.py" 新しい側   # 参考: 12・10 分前

- 先に a15_old_south_decks.py で、版ごとの買う時刻の表を作っておく。
- 14 分前のままにするもの: オッズの動きのモデル（月ごとに、それより前だけで学ぶ）・単勝の値付けの係数・枠連の勝つ確率の重みと払戻の見込みのモデル・推奨度の線。先生のモデルは時刻によらない。
- 買い目は south/backtest.decisions（strategy.decide と検査まで）がそのまま作る。
- その時刻で学び直した版は作れない（枠連の払戻の見込みのモデルが、14・12・10 分前の分しか無い）。代わりの表は a18_south_times.py。
出力は audit/古いオッズ/data/買い目-南関東-<期間>-<版>.parquet と、標準出力（K14 が保存済みと同じか）。
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import old_south  # noqa: E402
import setup  # noqa: E402
import ahead  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import board  # noqa: E402
import candidates  # noqa: E402
import chosen  # noqa: E402
import decision  # noqa: E402
import evaluate  # noqa: E402
import export  # noqa: E402
import forecast  # noqa: E402
import frame_value  # noqa: E402
import lightgbm as lgb  # noqa: E402
import moves  # noqa: E402
import numpy as np  # noqa: E402
import odds  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import pair_value  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import pricing  # noqa: E402
import strategy  # noqa: E402
import terms  # noqa: E402
import write_guard  # noqa: E402

FAR = "2099-01-01"
DRIFT = "drift_all"          # 締め切りの見立てに使う動き（勝ったときの動きは、決めた方式では使わない）


@dataclass
class Learned:
    """14 分前で学んだ中身（元の置き場で、断面を差し替える前に作る）。"""

    features: list[str]
    drifts: dict[str, lgb.Booster]                          # 月 → オッズの動きのモデル
    singles: list[tuple[str, str, pricing.Plan]]            # 使う日の始まり・終わり・単勝の係数
    weights: dict[str, list[float]]                         # 四半期 → 枠連の勝つ確率の重み
    rule: strategy.Rule = field(default_factory=lambda: chosen.RULE)


def drifts(last: str) -> tuple[list[str], dict[str, lgb.Booster]]:
    """moves.predict と同じ学び方で、月ごとのモデルだけを残す。"""
    deck, features = moves.load(old_odds.LEARNED, last)
    rows = moves.learnable(deck)
    trees, base_rows = moves.tree_plan(rows, features)[DRIFT]
    first, end = ahead.span(last) if last else (setup.PERIODS["作る"][0], setup.PERIODS["選ぶ"][1])
    out = {}
    for month in sorted(deck.loc[(deck["race_date"] >= first) & (deck["race_date"] < end), "race_date"].str[:7].unique()):
        past = moves.parts(rows[rows["race_date"] < f"{month}-01"])[DRIFT]
        out[month] = moves.fit(past, features, max(30, int(round(trees * (len(past) / base_rows) ** 0.5))))
    return features, out


def single_plans(table: pd.DataFrame) -> list[tuple[str, str, pricing.Plan]]:
    """単勝の係数。日の分け方は pricing.walk と pipeline.last と同じ（作るの中は半年を入れ替え、選ぶは作るの全部、最後はその前の全部で決める）。``table`` は 14 分前の値付けの表。"""
    table = table[table["ticket"] == "単勝"]
    date, split, build_end = table["race_date"], pair_value.SPLIT, setup.PERIODS["作る"][1]
    spans = (("", split, (date >= split) & (date < build_end)), (split, build_end, date < split), (build_end, base.FINAL_FROM, date < build_end), (base.FINAL_FROM, FAR, date < base.FINAL_FROM))
    return [(first, end, pricing.learn(table[use], "単勝")) for first, end, use in spans]


def learned(last: str) -> Learned:
    lines = json.loads(evaluate.LINES.read_text(encoding="utf-8"))[str(old_odds.LEARNED)]
    rule = replace(chosen.RULE, grades={"A": lines["10%"], "B": lines["30%"], "C": lines["50%"]})
    plans = single_plans(pd.read_parquet(terms.path(old_odds.LEARNED, chosen.FORM)))
    return Learned(*drifts(last), plans, pipeline.weights(old_odds.LEARNED, board.build(old_odds.LEARNED, form=chosen.FORM)), rule)


def prepare(minutes: int, last: str, known: Learned) -> None:
    """版の表に、14 分前で学んだオッズの動きを当てたものと、先生のずれを、自分の置き場に書く。"""
    tail = f"-K{minutes}{ahead.ending(last)}.parquet"
    deck = pd.read_parquet(setup.DATA / f"deck{tail}").astype({"venue_cat": "float32"})
    deck = deck[deck["race_date"].str[:7].isin(known.drifts)]
    out, months = deck[["race_id", "horse_no"]].assign(drift_all=np.nan, drift_win=np.nan), deck["race_date"].str[:7]
    for month in sorted(months.unique()):
        out.loc[months == month, DRIFT] = known.drifts[month].predict(deck.loc[months == month, known.features])
    out.to_parquet(setup.DATA / f"moves{tail}", index=False)
    forecast.predict(minutes, last).to_parquet(setup.DATA / f"raw{tail}", index=False)


def options(horses: pd.DataFrame, period: str, known: Learned) -> pd.DataFrame:
    """単勝と枠連の候補。いま差し替えてある断面を「14 分前」として読む。"""
    rows = candidates.single_rows(horses, candidates.bracket_strength(horses, old_odds.LEARNED, period))
    date = rows["race_date"]
    single = pd.concat([pricing.apply(rows[(date >= first) & (date < end)], "単勝", plan) for first, end, plan in known.singles], ignore_index=True)
    return pipeline.joined(single, frame_value.table(horses, old_odds.LEARNED, period, known.weights))


def decide(version: old_odds.Version, last: str, known: Learned) -> tuple[list[decision.Decision], set[str]]:
    period = last or "作る＋選ぶ"
    races = pd.concat([pipeline.races_of(name) for name in ([last] if last else setup.PERIODS)])
    odds._raw = old_odds.OldOdds(version.series, {old_odds.LEARNED: version.minutes})
    with old_south.moved(old_south.folder_of(version.series)):
        prepare(version.minutes, last, known)
        horses = board.build(version.minutes, last=last, form=chosen.FORM)
        old = board.build(version.minutes, last=last, form=chosen.FORM, stale=True)
    return backtest.decisions(backtest.inputs(horses, options(horses, period, known), races, old), races, known.rule)


def save(version: old_odds.Version, periods: tuple[str, ...], found: list[decision.Decision], missing: set[str]) -> None:
    bets, finished = decision.bet_table(found), set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    for period in periods:
        ids = set(pipeline.races_of(period)["race_id"])
        part = bets[bets["race_id"].isin(ids)]
        old_bets.save(setup.TARGET, period, version.name, part, {race: export.NO_ODDS if race in finished else export.NO_RESULT for race in missing & ids})
        print(f"{version.name}・{period}: 対象 {len(ids)}・買ったレース {part['race_id'].nunique()}・点数 {len(part)}・予想できない {len(missing & ids)}", flush=True)
        if version.name == "K14":
            print("  保存済みとの比べ:", old_bets.check(setup.TARGET, period, part), flush=True)


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(setup.TARGET)
    original, started = odds._raw, time.perf_counter()
    for last, periods in (("", tuple(setup.PERIODS)), (ahead.LAST, (ahead.LAST,))):
        odds._raw = original
        known = learned(last)
        print(f"{last or '作る＋選ぶ'}: 学び終えた（{time.perf_counter() - started:.0f} 秒）", flush=True)
        for version in old_odds.wanted(sys.argv[1:]):
            save(version, periods, *decide(version, last, known))
            print(f"  {time.perf_counter() - started:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
