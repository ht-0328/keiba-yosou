"""選んだ方式と今の方式の成績を、全レース（中止を除く）で数える。結果.md の表のもと。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k18_results.py"

- 確定オッズは使わない。買う時刻のオッズの無い・古いレースは「代替」の買い目で数える。
- 出力は kochi/18-成績.md と、data/bets-K<K>-<予算>.csv（全部の買い目）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import backtest  # noqa: E402
import common  # noqa: E402
import current_rule  # noqa: E402
import linear_model  # noqa: E402
import pandas as pd  # noqa: E402
import report  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402

PERIODS = {"作る": here.is_make, "選ぶ": here.is_choose, "合わせて": lambda date: date < here.FINAL_FROM}
HEAD = ["買い方", "期間", "対象", "購入率", "平均点数", "平均の円", "的中率", "回収率", "95%の幅", "上位1件を除く", "上位5件を除く", "上位10件を除く", "純利益", "最大連敗", "最大の落ち込み"]


def row(name: str, period: str, result: report.Result) -> list[str]:
    v = result.values
    if not v.get("購入レース"):
        return [name, period, f"{v['対象レース']:.0f}", "0%", *["－"] * 11]
    pct = common.pct
    return [name, period, f"{v['対象レース']:.0f}", pct(v["購入率"]), f"{v['平均点数']:.1f}", f"{v['購入額'] / v['購入レース']:,.0f}", pct(v["レースの的中率"]), pct(v["回収率"]), f"{pct(v['95%の幅の下'], 0)}〜{pct(v['95%の幅の上'], 0)}",
            *[pct(v[f"払戻の上位{n}件を除いた回収率"]) for n in (1, 5, 10)], f"{v['純利益']:,.0f}", f"{v['最大連敗']:.0f}", f"{v['最大の落ち込み']:,.0f}"]


def boards(minutes: tuple[int, ...]) -> dict[int, backtest.Board]:
    spare, out = pd.read_parquet(here.DATA / "scores-代替.parquet"), {}
    for k in minutes:
        lab = setup_race.Lab(k)
        out[k] = backtest.board(k, "作る＋選ぶ", lab.rows, setup_race.scores_of("本命", k, lab.rows), spare, lab.powers)
        if k == minutes[0]:
            out[0] = backtest.board(k, "作る＋選ぶ", lab.rows, setup_race.scores_of("本命", k, lab.rows), spare, lab.powers, everything=True)
    return out


def main() -> None:
    tables, text = boards((14, 12, 10, 8)), ["# 選んだ方式と今の方式の成績", "", "買う時刻のオッズの無い・古いレースは、材料から見込んだ売れ方で組んだ「代替」の買い目。確定オッズは、予想にも買い目にも使っていない。", ""]
    made, bets = {}, {}
    for k in (14, 12, 10, 8, 0):
        for budget in (None, *strategy.PLANS):
            made[k, budget] = backtest.decided(tables[k], budget=budget)
            bets[k, budget] = backtest.bet_table(tables[k], made[k, budget])
            bets[k, budget].to_csv(here.DATA / f"bets-K{k}-{budget or '推奨度ごと'}.csv", index=False, encoding="utf-8")
    now = {k: current_rule.bets(k) for k in (14, 12, 10)}
    wide = current_rule.bets(14, everywhere=True)
    names = {14: "14分前", 12: "12分前", 10: "10分前（参考）", 8: "8分前（参考）", 0: "全部を代替にしたとき"}
    lines = [row(f"新しい方式 {names[k]} {f'{budget:,}円' if budget else '推奨度ごと'}", period, backtest.within(tables[k], bets[k, budget], "", mask)) for k in (14, 12, 10, 8, 0) for budget in (None, *reversed(strategy.PLANS)) for period, mask in PERIODS.items()]
    text += ["## 新しい方式（時刻と予算ごと。どれも全レースで買い目を出す）", "", common.table(HEAD, lines), ""]
    lines = [row(f"今の方式 {names[k]}", period, backtest.within(tables[k], table, "", mask)) for k, table in now.items() for period, mask in PERIODS.items()]
    lines += [row("今の方式を範囲の外にも当てる 14分前", period, backtest.within(tables[14], wide, "", mask)) for period, mask in PERIODS.items()]
    same = set(now[14]["race_id"])
    lines += [row("新しい方式を、今の方式が買い目を出したレースだけで 14分前 3,000円", period, backtest.within(tables[14], bets[14, 3000], "", mask, same)) for period, mask in PERIODS.items()]
    text += ["## 今の本番の方式（年ごとに、それより前だけで学び直したもの。1点 100 円）", "", common.table(HEAD, lines), ""]
    main_bets, main_made = bets[14, 3000], made[14, 3000]
    spare, plain = {view.race_id for view in tables[14].fallback}, set(linear_model.plain_finals())
    every = set(tables[14].races["race_id"])
    groups = {"通常の買い目": every - spare, "代替の買い目": spare, "「一発逆転」の番組": every - plain, "ふつうの番組": plain, **{f"推奨度 {grade}": {one.race_id for one in main_made if one.confidence == grade} for grade in "ABCD"}}
    lines = [row(name, period, backtest.within(tables[14], main_bets, "", mask, races)) for name, races in groups.items() for period, mask in PERIODS.items()]
    text += ["## 新しい方式（14分前・3,000円）の内わけ", "", common.table(HEAD, lines), ""]
    lines = [row(f"推奨度 {grade} {budget:,}円", period, backtest.within(tables[14], bets[14, budget], "", mask, groups[f"推奨度 {grade}"])) for budget in (1000, 500) for grade in "ABC" for period, mask in PERIODS.items()]
    text += ["### 推奨度と予算", "", common.table(HEAD, lines), ""]
    for title, favorite_top in (("割安な馬が ◎（選んだ形）", False), ("1番人気が ◎", True)):
        rows = backtest.mark_rows(tables[14], backtest.decided(tables[14], budget=3000, favorite_top=favorite_top))
        dates = rows["race_id"].map(tables[14].races.set_index("race_id")["date"])
        for period in ("作る", "選ぶ"):
            text += [f"## 印ごとの成績: {title}（{period}・14分前・3,000円）", "", common.table(backtest.MARK_HEAD, backtest.mark_table(rows[PERIODS[period](dates)])), ""]
    results = [backtest.within(tables[14], bets[14, None], f"新しい方式 {period}", PERIODS[period]) for period in ("作る", "選ぶ")]
    results += [backtest.within(tables[14], now[14], f"今の方式 {period}", PERIODS[period]) for period in ("作る", "選ぶ")]
    text += ["## 決められた項目の成績（14分前。新しい方式は推奨度ごとの予算、今の方式は1点 100 円）", "", report.markdown(results, detail=False), "", report.markdown(results[:2]).split("### 新しい方式 作る: 年別", 1)[-1].join(["### 新しい方式 作る: 年別", ""])]
    (here.OUT / "18-成績.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text)[:14000])


if __name__ == "__main__":
    main()
