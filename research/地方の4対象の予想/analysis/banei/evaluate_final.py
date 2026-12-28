"""最後の評価（2026-04〜）を、決めた方式で1回だけ数える。**親だけが流す。**

    evaluate_final.py 練習          … 「選ぶ」の期間を、最後の評価と同じ道すじで数え、保存済みの買い目と同じになるかを確かめる（門は開けない）
    evaluate_final.py 最後          … 門を開けて、最後の評価の期間を数える（「決めた方式-ばんえい.md」が要る。2回目は止まる）
    evaluate_final.py 最後 もう一度 … 同じ方式のまま、表だけを作り直す

道すじ: 材料 → 1段目（四半期ごとに、それより前だけで学び直す・種は SEEDS）→ 2段目（月ごと）→ 組の表 → strategy.decide → 精算と報告。
主な成績は発走 14 分前（10 分前に始める通知が使える分）、次は 12 分前。
出力: banei/最後の評価-K<分>.md と、合算用の data/bets-ばんえい-最後-K<分>.parquet ほか（saved.py）。
"""

from __future__ import annotations

import sys

import pandas as pd

import runs
import backtest
import base
import common
import decision
import final_gate
import money
import n03_features
import n04_ability
import pipeline
import report
import saved
import strategy

SEEDS = [1, 2, 3, 4]
MINUTES = 14
SECOND = 12
FORM = "混ぜる"
KEYS = ["race_id", "ticket", "a", "b", "c"]


def missing_from(main: pd.DataFrame, backup: pd.DataFrame) -> pd.DataFrame:
    """主の表に無いレースだけを、オッズを使わない形の表から足す。"""
    return pd.concat([main, backup[~backup["race_id"].isin(set(main["race_id"]))]], ignore_index=True)


def fresh_result(made: list[decision.Decision], missing: dict[str, str], whole: report.Result, book: money.Book) -> report.Result | None:
    """最後の評価のうち、前の研究でも見ていない日（2026-11-24〜）だけの成績。"""
    first = base.UNSEEN_FROM[base.BANEI]
    some = whole.races[whole.races["date"] >= first]
    ids = set(some["race_id"])
    bets = decision.bet_table([one for one in made if one.race_id in ids])
    return report.evaluate(f"うち {first} 以後（前の研究も見ていない）", some, bets, book, set(missing) & ids) if len(bets) else None


def run(period: str, minutes: int, book: money.Book, backup: tuple[pd.DataFrame, pd.DataFrame], practice: bool) -> None:
    horses, table = pipeline.tables("作る＋選ぶ" if practice else "最後", minutes, SEEDS)[FORM]
    made, missing = backtest.decisions(period, horses, table, book, backup=backup)
    horses, table = missing_from(horses, backup[0]), missing_from(table, backup[1])
    results = [backtest.evaluate("決めた方式", period, made, missing, book, table, horses)]
    if practice:
        old = pd.read_parquet(base.DATA / f"bets-{base.BANEI}-{period}-K{minutes}.parquet")
        now = decision.bet_table(made)
        same = old.merge(now, on=[*KEYS, "stake"], how="outer", indicator=True)["_merge"].eq("both")
        print(f"{minutes} 分前: 保存済みの買い目 {len(old)}・練習の買い目 {len(now)}・同じ {int(same.sum())}", flush=True)
    else:
        saved.save(period, minutes, made, missing, horses, table)
        part = fresh_result(made, missing, results[0], book)
        results += [part] if part else []
    lines = [f"# ばんえい: 最後の評価（{period}・発走 {minutes} 分前・{FORM}形・種 {len(SEEDS)} つの平均）", "", *[f"- {report.line(result)}" for result in results], "", report.markdown(results), "",
             "## 見送りの理由", "", *[f"- {reason}: {count}" for reason, count in backtest.skip_reasons(made).most_common()], *[f"- 予想できない（{reason}）: {list(missing.values()).count(reason)}" for reason in sorted(set(missing.values()))], "",
             "## 印ごとの成績", "", backtest.mark_table(period, made, horses, book).round(3).to_markdown(), "", "## 推奨度ごとの成績", "", backtest.by_confidence(results[0]).round(3).to_markdown(), ""]
    (runs.FOLDER / f"最後の評価{'-練習' if practice else ''}-K{minutes}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[:4]), flush=True)


def main() -> None:
    common.lower_priority()
    practice = sys.argv[1] != "最後"
    if not practice:
        final_gate.open_once(base.BANEI, "親", again="もう一度" in sys.argv)
        n03_features.make("最後")
        for seed in SEEDS:
            n04_ability.fit(seed, "最後")
    period, source = ("選ぶ", "作る＋選ぶ") if practice else ("最後", "最後")
    backup, book = pipeline.blind_backup(source, SEEDS), money.Book.read()
    for minutes in (MINUTES, SECOND):
        run(period, minutes, book, backup, practice)
    print(strategy.PLAN)


if __name__ == "__main__":
    main()
