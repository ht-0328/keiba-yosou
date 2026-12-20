"""学習した重賞専用モデルで、保存済みの当日予想に対する比較用の順位と買い目を作る。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "tools")]

from 今週の予想.combo_value_picker import ComboValuePicker
from 今週の予想.combo_value_rule import ALL_RACES, ComboValueRule
from 今週の予想.danger_first import DangerFirst
from 今週の予想.model_folders import DEFAULT_MODELS
from 今週の予想.race_boards import RaceBoards
from 今週の予想.stakes_materials import StakesMaterials
from 今週の予想.ticket_rules import is_graded
from 今週の予想.unrated_numbers import unrated_numbers
from 共通 import db, facts
from 共通.as_of_view import AsOfView
from 共通.stakes import GRADE_NAMES
from 重賞の買い方.analysis.graded_portfolio import KINDS, choose, summary, supplement
from 重賞の買い方.analysis.graded_strength import FEATURES, features, predict
from 重賞の買い方.specialist import OUT, REPORTS

from yosou.shared.betting import ticket_kind
from yosou.shared.repository import (
    ComboBlendWeightsRepository,
    PayoutRepository,
    RaceDayRange,
)


def entries(forecast, through):
    header = forecast["header"]
    if not is_graded(header) or forecast["timing"] != "当日" or header["日付"] <= through:
        raise ValueError("学習最終日より後の中央の平地重賞の当日予想を指定してください")
    at = datetime.fromisoformat((forecast.get("inputs") or {}).get("基準時刻") or forecast["made_at"])
    post = datetime.fromisoformat(header["日付"] + "T" + header["発走"])
    if at >= post:
        raise ValueError("発走後の予想は使えません")
    lack = StakesMaterials().lack(forecast)
    if lack:
        raise ValueError(lack)
    horses = pd.DataFrame(forecast["horses"])
    if not horses.win_odds.gt(0).all() or horses.horse_no.isna().any():
        raise ValueError("馬番または単勝オッズ不足")
    return at, horses.assign(
        race_id=forecast["rid"],
        day=pd.Timestamp(header["日付"]),
        grade={v: k for k, v in GRADE_NAMES.items()}[header["クラス"]],
        venue=header["競馬場"],
        surface=header["コース"].split("・")[0],
        distance_m=int(header["距離"]),
    )


def candidates(con, x, at, kinds, excluded):
    """締め切り前の全組で確率をそろえ、除外はその後に行う。"""
    rules = tuple(ComboValueRule(ticket_kind(k), ALL_RACES, 0.0, float("inf"), True) for k in kinds if k != "単勝")
    picker = ComboValuePicker(rules, ComboBlendWeightsRepository(DEFAULT_MODELS).load())
    rid = x.race_id.iloc[0]
    view = AsOfView(con, at).install()
    try:
        boards = RaceBoards(con, rid).many(picker.needed())
    finally:
        view.remove()
    frames = []
    if "単勝" in kinds:
        win = x[~x.horse_no.isin(excluded)]
        frames.append(
            pd.DataFrame(
                {
                    "race_id": rid,
                    "kind": "単勝",
                    "combo": win.horse_no.astype(str).str.zfill(2),
                    "odds": win.win_odds,
                    "floor": 0.0,
                    "p0": win.base_win,
                    "p1": (win.win + win.base_win) / 2,
                    "p2": win.win,
                }
            )
        )
    for rule, combos in zip(rules, picker.candidates(x, boards)):
        if combos.empty:
            continue
        kind = rule.ticket_type.label
        n, ordered, floor = KINDS[kind]
        allowed = combos.odds.le(1000)
        edge = np.zeros(len(combos))
        for i in range(1, n + 1):
            target = "win" if ordered and i == 1 else "place"
            ratio = pd.Series((x[target] / x["base_" + target]).to_numpy(), index=x.horse_no)
            numbers = combos[f"h{i}"]
            edge += np.log(numbers.map(ratio).to_numpy())
            allowed &= ~numbers.isin(excluded)
        for j in (1, 2):
            p = combos.probability * np.exp(edge * j / 2)
            combos[f"p{j}"] = p / p.sum()
        combos["p0"] = combos.probability
        frames.append(combos.loc[allowed, ["race_id", "combo", "odds", "p0", "p1", "p2"]].assign(kind=kind, floor=floor))
    if not frames:
        raise ValueError("券種の発走前オッズまたは重み不足")
    return pd.concat(frames, ignore_index=True)


def settle(con, bets):
    """確定成績は選択完了後にだけ読む。払戻が未登録のレースを外れにしない。"""
    days = pd.to_datetime(bets.race_id.str[:8])
    period = RaceDayRange(days.min().date(), days.max().date())
    parts = []
    for kind, group in bets.groupby("kind"):
        payouts = PayoutRepository(con, ticket_kind(kind)).read(period)
        paid = payouts.groupby(["race_id", "combo"], as_index=False).yen.sum()
        known = group[group.race_id.isin(paid.race_id)]
        part = known.merge(paid, how="left", on=["race_id", "combo"])
        parts.append(part.assign(paid=part.yen.fillna(0)))
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, help="今週の予想の1レースのJSON。省略時は学習後の保存分")
    parser.add_argument("--settle", action="store_true", help="終了分を精算")
    parser.add_argument("--supplement", action="store_true", help="通常の組が残らないレースだけ専用モデルで補完する探索案")
    args = parser.parse_args()
    model = json.loads((OUT / "重賞専用.json").read_text(encoding="utf-8"))
    if model["features"] != list(FEATURES):
        raise ValueError("特徴量の版が異なるため学習し直してください")
    strength, kinds, limit = json.loads((OUT / "選択.json").read_text(encoding="utf-8"))
    folder = OUT / ("個別" if args.forecast else "発走前")
    if args.supplement:
        folder = folder / "補完案"
        kinds = (*KINDS, "単勝")
    folder.mkdir(exist_ok=True, parents=True)
    files = [args.forecast] if args.forecast else sorted((REPORTS / "今週の予想").glob("????-??-??/????????????????.json"))
    targets, skipped = {}, []
    for path in files:
        if not args.forecast and path.parent.name <= model["through"]:
            continue
        f = json.loads(path.read_text(encoding="utf-8"))
        if not args.forecast and not is_graded(f["header"]):
            continue
        try:
            at, horses = entries(f, model["through"])
        except ValueError as err:
            if args.forecast:
                raise
            skipped.append((f["rid"], str(err)))
            continue
        targets[f["rid"]] = (at, horses, set(DangerFirst.of(f).dangers) | unrated_numbers(f))
    if not targets:
        raise ValueError("予測可能な当日予想なし")
    bets = []
    with db.open_db() as con:
        facts.ensure_facts(con)
        data = features(con, pd.concat([t[1] for t in targets.values()], ignore_index=True))
        scores = predict(data, model["models"])
        for rid, x in scores.groupby("race_id"):
            at, _, excluded = targets[rid]
            ranking = x[["horse_no", "win", "place"]].assign(excluded=x.horse_no.isin(excluded))
            ranking.sort_values("place", ascending=False).to_csv(folder / f"{rid}-順位.csv", index=False, encoding="utf-8-sig")
            try:
                pool = candidates(con, x, at, kinds, excluded)
            except ValueError as err:
                skipped.append((rid, str(err)))
                continue
            chosen = supplement(pool) if args.supplement else choose(pool, strength, kinds, limit)
            if chosen.empty:
                skipped.append((rid, "条件を満たす組がない"))
            else:
                bets.append(chosen.assign(as_of=at))
        pd.DataFrame(skipped, columns=["race_id", "理由"]).to_csv(folder / "対象外.csv", index=False, encoding="utf-8-sig")
        if not bets:
            raise ValueError("買い目なし")
        bought = pd.concat(bets, ignore_index=True)
        bought.to_csv(folder / "買い目.csv", index=False, encoding="utf-8-sig")
        if args.settle:
            done = settle(con, bought)
            if not done.empty:
                done.to_csv(folder / "精算済.csv", index=False, encoding="utf-8-sig")
                pd.DataFrame([summary(done)]).to_csv(folder / "結果.csv", index=False, encoding="utf-8-sig")
    print(folder)


if __name__ == "__main__":
    main()
