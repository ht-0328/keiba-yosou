"""選んだ形（chosen.py）を、作る・選ぶの全レースで strategy.decide に通し、money.py で精算して成績を全部出す。

    python evaluate.py            # 出力は south/12-選んだ形の成績.md（表の全部）
最後の評価は evaluate_final.py が、同じ ``texts`` を「最後」の期間で呼ぶ。
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import pandas as pd
import setup

import ahead
import backtest
import base
import bench
import chosen
import common
import decision
import export
import money
import odds
import pipeline
import report
import strategy

BUDGETS = (500, 1000, 2000, 3000)
RATES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.00)
LINES = setup.DATA / "購入率の線.json"          # 購入率 → レースの点の線（「作る」で決めたもの。最後の評価でも同じ線を使う）


def summary_row(title: str, result: report.Result) -> list[str]:
    v = result.values
    return [title, f"{v['購入レース']:.0f}/{v['対象レース']:.0f}", common.pct(v["購入率"]), f"{v['平均点数']:.1f}", common.pct(v["レースの的中率"]), common.pct(v["回収率"]),
            f"{common.pct(v['95%の幅の下'], 0)}〜{common.pct(v['95%の幅の上'], 0)}", common.pct(v["払戻の上位5件を除いた回収率"]), f"{v['購入額']:,.0f}", f"{v['純利益']:+,.0f}", f"{v['最大の落ち込み']:,.0f}", f"{v['最大連敗']:.0f}"]


HEAD = ["形", "購入レース", "購入率", "平均点数", "的中率", "回収率", "95%の幅", "上位5件を除く", "購入額", "純利益", "最大の落ち込み", "最大連敗"]


def marks_text(found: list, horses: pd.DataFrame, ids: set[str]) -> str:
    out = []
    for title, only in (("買ったレース", True), ("全レース", False)):
        table = backtest.marks_table([item for item in found if item.race_id in ids], horses, only)
        rows = [[mark, f"{int(row.頭数):,}", *[common.pct(row[name]) for name in ("勝率", "連対率", "三着内率", "単勝回収率", "複勝回収率")], f"{row.平均人気:.1f}", f"{row.平均オッズ:.1f}"] for mark, row in table.iterrows()]
        out += [f"#### 印ごと（{title}）", "", common.table(["印", "頭数", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率", "平均人気", "平均オッズ"], rows), ""]
    return "\n".join(out)


def scores_of(given: backtest.Inputs, rule: strategy.Rule) -> pd.Series:
    """買うレースの点（1 円あたりの期待の利益）。"""
    return pd.Series({race: strategy.race_score(good) for race, options in given.options.items() if len(good := strategy.options_for(options, given.sold.get(race, ()), rule))})


def rate_lines(offset: int, scores: pd.Series) -> dict[str, float]:
    """購入率ごとの線。「作る」のレースの点の高い順に、対象の全レースのその割合だけ買う線。いちど決めたら保存したものを使う。"""
    saved = json.loads(LINES.read_text(encoding="utf-8")) if LINES.exists() else {}
    if str(offset) not in saved:
        ids = set(pipeline.races_of("作る")["race_id"])
        made, total = scores[scores.index.isin(ids)].sort_values(ascending=False), len(set(bench.races()["race_id"]) & ids)
        saved[str(offset)] = {f"{rate:.0%}": 0.0 if rate >= 1 or round(total * rate) > len(made) else float(made.iloc[round(total * rate) - 1]) for rate in RATES}
        LINES.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return saved[str(offset)]


def grades_text(result: report.Result) -> str:
    done = result.settled
    table = done.groupby("confidence").agg(races=("race_id", "nunique"), stake=("stake", "sum"), paid=("paid", "sum"))
    rows = [[name, f"{int(row.races):,}", common.pct(row.paid / row.stake)] for name, row in table.iterrows()]
    return common.table(["推奨度", "レース", "回収率"], rows)


def texts(periods: tuple[str, ...], source: str, book: money.Book, rule=chosen.RULE) -> str:
    """``periods`` の成績の表の全部。``source`` は pipeline.given に渡す期間（「作る＋選ぶ」か、最後・練習）。"""
    out, head = [], []
    for offset in (chosen.MAIN, chosen.LATE):
        given, horses = pipeline.given(offset, source)
        races = {name: pipeline.races_of(name) for name in periods}
        whole = pd.concat(races.values(), ignore_index=True)
        scores = scores_of(given, rule)
        lines = rate_lines(offset, scores)
        rule = replace(rule, grades={"A": lines["10%"], "B": lines["30%"], "C": lines["50%"]})          # 推奨度: 「作る」のレースの点の上位 10%・30%・50%、残りは D
        found, missing = backtest.decisions(given, whole, rule)
        live = odds.live(setup.TARGET, ahead.odds_period(source), offset)[1]
        facts = export.with_facts(decision.bet_table(found), horses, live)
        for name in periods:
            export.save(name, offset, races[name], found, missing, facts, setup.DATA if name == ahead.PRACTICE else base.DATA)          # 練習の分は、合算に使う場所に置かない
        results = [report.evaluate(f"{offset}分前・{name}", races[name], facts[facts["race_id"].isin(set(races[name]["race_id"]))], book, missing & set(races[name]["race_id"])) for name in periods]
        head += [summary_row(result.title, result) for result in results]
        for result in results:
            print(report.line(result), flush=True)
        out += [f"## 発走 {offset} 分前", "", report.markdown(results), ""]
        for name, result in zip(periods, results):
            ids = set(races[name]["race_id"])
            reasons = backtest.skip_reasons([item for item in found if item.race_id in ids])
            out += [f"### {name}: 印・推奨度・見送りの理由（{offset} 分前）", "", marks_text(found, horses, ids), "#### 推奨度ごと", "", grades_text(result), "", "見送りの理由: " + "・".join(f"{key} {count}" for key, count in reasons.items()), ""]
        rows = []
        for budget in BUDGETS:
            bets = backtest.bets_only(given, whole, replace(rule, budget=budget))
            rows += [summary_row(f"{budget:,} 円・{name}", report.evaluate("予算", races[name], bets[bets["race_id"].isin(set(races[name]["race_id"]))], book)) for name in periods]
        out += [f"### 1レースの予算ごと（{offset} 分前）", "", common.table(HEAD, rows), ""]
        rows = []
        for rate, line in lines.items():          # 点が線に届くレースの買い目だけを残す（score_min に線を置いた判断と同じになる。tests で確かめる）
            again = [item for item in found if scores.get(item.race_id, 0.0) >= line]
            rows += [summary_row(f"購入率 {rate}（点の線 {line:+.3f}）・{name}", backtest.result("購入率", again, missing, races[name], book)) for name in periods]
        out += [f"### 購入率ごと（{offset} 分前。線は「作る」で決めた）", "", common.table(HEAD, rows), ""]
    return "\n".join(["## まとめ", "", common.table(HEAD, head), "", *out])


def main() -> None:
    common.lower_priority()
    text = texts(tuple(setup.PERIODS), "作る＋選ぶ", money.Book.read())
    (setup.OUT / "12-選んだ形の成績.md").write_text("# 選んだ形の成績（南関東）\n\n" + text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
