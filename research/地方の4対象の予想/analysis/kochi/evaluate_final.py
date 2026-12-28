"""最後の評価（2026-04-01〜）を、決めた方式で1回だけ数える。**親だけが流す。** 先に 最後の評価/決めた方式-高知ファイナル.md が要る。

    evaluate_final.py 練習            … 「選ぶ」の期間を、最後の評価と同じ道すじで数える（門は開けない。コードの確かめ用）
    evaluate_final.py 最後            … 門を開けて数える（2回目は止まる）
    evaluate_final.py 最後 もう一度   … 方式の文書が前と同じときだけ、表を作り直す

前もって済ませておくこと: b01_extract.py（払戻）と b03_snapshots.py 0B41（発走前のオッズ）。
道すじ: 材料の表（k01）→ 予想（2026-03-31 までのファイナルと高知の全レースで1回学ぶ。期間の途中で学び直さない）→ 代替の予想（no_odds）→ strategy.decide → 精算と報告。
売れ方の指数は、2025 年までのファイナルで決めた値（data/price-K<K>.json の 2026 年）をそのまま使う。
出力: kochi/最後の評価.md（練習のときは 最後の評価-練習.md）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import final_fit  # noqa: E402
import final_gate  # noqa: E402
import k01_table  # noqa: E402
import linear_model  # noqa: E402
import market  # noqa: E402
import no_odds  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import report  # noqa: E402
import strategy  # noqa: E402

MINUTES, END = (14, 12), base.PERIODS[here.TARGET]["最後"][1]
NAMES = linear_model.columns(linear_model.USED)


def powers_of(k: int) -> dict[int, dict[str, np.ndarray]]:
    found = json.loads((here.DATA / f"price-K{k}.json").read_text(encoding="utf-8"))
    return {int(year): {ticket: np.array(value) for ticket, value in part.items()} for year, part in found.items()}


def seen_horses(table: pd.DataFrame, k: int, period: str) -> pd.DataFrame:
    """その期間の、全レースの馬。買う時刻のオッズのあるレースは見えていた馬だけ、無いレースは表の全部の馬（odds は空）。"""
    live = market.finals(table, k, period, allow_final=False)
    first, end = base.PERIODS[here.TARGET][period]
    rest = table[table["is_target"] & (table["race_date"] >= first) & (table["race_date"] < end) & ~table["race_id"].isin(set(live["race_id"]))]
    rest = rest.assign(odds=np.nan, place_low=np.nan, source="オッズなし", frame=rest["frame_no"].astype(int))
    return pd.concat([live, rest], ignore_index=True)


def spare_scores(data: final_fit.Data, rows: pd.DataFrame, starts: list[str]) -> pd.DataFrame:
    """代替の点数（全レース）。市場の列は、入れたあとで見込みに置き換わる。"""
    ready = linear_model.prepared(rows.assign(lm=0.0, pop_now=0.0))
    parts = []
    for start, end in zip(starts, [*starts[1:], "2099-01-01"]):
        now = ready[(ready["race_date"] >= start) & (ready["race_date"] < end)]
        if len(now):
            parts.append(no_odds.scores(*no_odds.fit(data.learn, start), now))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    practice = sys.argv[1] != "最後"
    period, table_end = ("選ぶ", here.FINAL_FROM) if practice else ("最後", END)
    if not practice:
        final_gate.open_once(here.TARGET, "kochi/evaluate_final.py", again="もう一度" in sys.argv)
        k01_table.main(table_end)
    starts = [start for start in final_fit.STARTS[:-1] if start >= "2024"] if practice else [here.FINAL_FROM]
    table = pd.read_parquet(here.table_file(table_end))
    data = final_fit.Data(MINUTES, "作る＋選ぶ" if practice else "最後", table_end)
    scores, _ = final_fit.walk(data, NAMES, starts=starts)
    results, extra = [], []
    for k in MINUTES:
        rows = seen_horses(table, k, period)
        board = backtest.board(k, period, rows, scores[k], spare_scores(data, rows, starts), powers_of(k))
        made = backtest.decided(board)
        bets = backtest.bet_table(board, made)
        results.append(backtest.within(board, bets, f"{period}・{k}分前・推奨度ごとの予算（決めた方式）"))
        if not practice:
            backtest.save_for_total(board, bets, period)
        same = backtest.bet_table(board, backtest.decided(board, budget=3000))
        extra += [f"- 参考（どのレースも 3,000 円）: {report.line(backtest.within(board, same, f'{k}分前'))}"]
        missing = sorted(set(board.races["race_id"]) - set(bets["race_id"]))
        extra += [f"- {k}分前: 通常 {len(board.normal)} レース・代替 {len(board.fallback)} レース・買い目の無いレース {missing}", ""]
        for title, races in {"通常": {view.race_id for view in board.normal}, "代替": {view.race_id for view in board.fallback}, **{f"推奨度 {grade}": {one.race_id for one in made if one.confidence == grade} for grade in "ABCD"}}.items():
            part = backtest.within(board, bets, f"{k}分前 {title}", races=races)
            if part.values.get("購入レース"):
                extra.append(f"- {report.line(part)}")
        extra += ["", common.table(backtest.MARK_HEAD, backtest.mark_table(backtest.mark_rows(board, made))), ""]
        if not practice and k == MINUTES[0]:
            fresh = base.UNSEEN_FROM[here.TARGET]
            part = backtest.within(board, bets, f"うち {fresh} 以後（だれも見ていない）・{k}分前", lambda date: date >= fresh)
            results += [part] if part.values.get("購入レース") else []
    text = [f"# 高知ファイナルの最後の評価（{period}）", "", *[f"- {report.line(result)}" for result in results], "", *extra, report.markdown(results)]
    (here.OUT / ("最後の評価-練習.md" if practice else "最後の評価.md")).write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text[:4 + len(results)]))


if __name__ == "__main__":
    main()
