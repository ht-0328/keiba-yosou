"""古い断面で作った買い目（a12〜a14・a16・a17）を共通の精算で数え、対象 × 期間 × 版の成績と、今の届き方での見込みを表にする。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a19_old_tables.py"

- 期間は 作る・選ぶ・最後・3期間を通して と、発表が1分おきだった時期だけ（K の違いが、そのまま断面の古さの違いになる）。4対象の合計は、対象がそろう期間で数える。
- 「今の届き方」は、2026-12-26 からの通知が実際に使った発表の古さの割合で、5分おきの2つの版（発走の約 16 分前の発表で決めたとき・約 21 分前の発表で決めたとき）を混ぜた見込み。
出力は audit/古いオッズ/data/成績.csv（文章の形の結果.md は a20_old_report.py が作る）。
"""

from __future__ import annotations

import sys
import time
from functools import cache
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import a22_arrivals_now as arrivals  # noqa: E402
import base  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import old_scores as scores  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import settle  # noqa: E402
import write_guard  # noqa: E402

FILE = old_odds.DATA / "成績.csv"
BASIS, NOW = "K14", "今の届き方"
NEAR = 18                     # 発走の何分前までの発表を「約 16 分前」の組に入れるか（次の発表は約 21 分前）
FRESH, LATE = "5分おき4-K16", "5分おき4-K17"
OWN = (scores.BUILD, scores.CHOOSE, scores.LAST, scores.ALL_THREE, scores.EVERY_MINUTE)
TOGETHER = (scores.LAST, scores.TOGETHER, scores.ALL_THREE, scores.EVERY_MINUTE)
AGAIN = {base.KOCHI_FINAL, base.BANEI}          # 学び直しの版を作った対象
CHANGED = ("買い目が変わったレース", "その中の当たり・14分前", "その中の当たり・この版")
WEIGHTED = {"対象レース": "対象レース", "買い目を出したレース": "買い目を出したレース", "買い目提示率": "買い目提示率", "買ったレース": "購入レース", "購入率": "購入率", "購入額": "購入額", "払戻額": "払戻額", "純利益": "純利益"}


def shares() -> dict[str, float]:
    """発表が5分おきになってからの通知が使った発表の、古さの割合（a22 の記録から）。"""
    fresh = float((pd.read_csv(arrivals.FILE)["発走の何分前"] <= NEAR).mean())
    return {FRESH: fresh, LATE: 1.0 - fresh}


@cache
def score(target: str, span: scores.Span, version: str) -> scores.Score:
    return scores.score(target, span, version)


def row(target: str, span: scores.Span, version: str) -> dict[str, object]:
    found = score(target, span, version)
    low, high = found.values["95%の幅の下"], found.values["95%の幅の上"]
    changed = scores.swapped(found.result.settled, score(target, span, BASIS).result.settled)
    return {"対象": target, "期間": span.name, "版": version, **{name: found.values[key] for name, key in WEIGHTED.items()}, "代替": found.spare, "点数": found.points, "的中率": found.values["レースの的中率"],
            "回収率": found.values["回収率"], "下": low, "上": high, "上位5件を除く": found.values["払戻の上位5件を除いた回収率"], **gap(found, score(target, span, BASIS)),
            "K14と同じ点": scores.shared_points(target, span, version, BASIS) if span.days == scores.EVER else float("nan"), **dict(zip(CHANGED, changed))}


def gap(found: scores.Score, basis: scores.Score) -> dict[str, float]:
    return gaps(found.days, found.by_race, basis)


def gaps(days: pd.DataFrame, races: pd.DataFrame, basis: scores.Score) -> dict[str, float]:
    """14 分前との差と、その幅と、入れ替わりの大きいレースを除いた差。"""
    return {**dict(zip(("差", "差の下", "差の上"), scores.gap(days, basis.days))), "続いて出る差": scores.steady_gap(races, basis.by_race)}


def expected(target: str, span: scores.Span, weights: dict[str, float]) -> dict[str, object]:
    """今の届き方での見込み。金額とレース数は、割合で混ぜた平均。"""
    found = {version: score(target, span, version) for version in weights}
    days, races = [scores.mixed({version: getattr(one, name) for version, one in found.items()}, weights) for name in ("days", "by_race")]
    mean = {name: sum(weights[version] * one.values[key] for version, one in found.items()) for name, key in WEIGHTED.items()}
    kept = sum(weights[version] * one.values["払戻の上位5件を除いた回収率"] * one.values["購入額"] for version, one in found.items())
    hits = sum(weights[version] * one.values["的中レース"] for version, one in found.items())
    low, high = settle.interval(days)
    return {"対象": target, "期間": span.name, "版": NOW, **mean, "代替": sum(weights[version] * one.spare for version, one in found.items()), "点数": sum(weights[version] * one.points for version, one in found.items()),
            "的中率": hits / mean["買ったレース"], "回収率": scores.rate(days), "下": low, "上": high, "上位5件を除く": kept / mean["購入額"], **gaps(days, races, score(target, span, BASIS)), "K14と同じ点": float("nan")}


def versions(target: str, span: scores.Span) -> list[str]:
    """数える版の名前。学び直しの版は、その期間の買い目が全部できているものだけ。"""
    again = [old_odds.again(version) for version in old_odds.RELEARNED] if target in AGAIN else []
    ready = [name for name in again if all(old_bets.path_of("買い目", one, period, name).exists() for one, period in scores.parts(target, span.period))]
    return [version.name for version in (*old_odds.VERSIONS, *old_odds.FRESHER)] + ready


def main() -> None:
    write_guard.install(old_odds.OUT)
    for target in base.TARGETS:
        opened.confirm(target)
    weights, rows, started = shares(), [], time.perf_counter()
    print("今の届き方の割合:", weights, flush=True)
    for target in (base.BANEI, base.GRADED, base.KOCHI_FINAL, base.SOUTH, scores.WHOLE):
        for span in TOGETHER if target == scores.WHOLE else OWN:
            rows += [row(target, span, name) for name in versions(target, span)] + [expected(target, span, weights)]
            print(f"{target}・{span.name}: {time.perf_counter() - started:.0f} 秒", flush=True)
    pd.DataFrame(rows).assign(**{f"割合{name}": share for name, share in weights.items()}).to_csv(FILE, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
