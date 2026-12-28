"""券種ごとに、買うレースの割合（購入率）と点数を変えて、成績を比べる。線は作る期間で決め、選ぶ期間にそのまま当てはめる。

    uv run python "research/地方の予想の作り直し/analysis/a15_rate_grid.py" 12 full              # 作る期間と選ぶ期間の表。券種ごとの決まりも1つずつ決めて残す
    uv run python "research/地方の予想の作り直し/analysis/a15_rate_grid.py" 12 full --final      # 決めた決まりを、最後の評価の期間に当てはめる（1回だけ）

- レースの並べ方: そのレース・その券種でいちばん期待値の高い組の期待値（確率の下限 P_MIN を満たす組だけ）。
- 購入率 x% の線 = 作る期間のレースを並べたときの上位 x% の境目。選ぶ期間には、その線をそのまま使う（選ぶ期間の成績では線を動かさない）。
- 買うレースでは、期待値の高い順に k 点（1・3・5・10・20）。期待値が 1.0 に届かない組は買わない線も比べる。
- 券種ごとの決まり: 購入率 5〜30% の線のうち、「作る期間と選ぶ期間の回収率の低いほう」がいちばん高い（購入率の線・点数）を、コードで1つ選ぶ
  （data/ticket-rules-K<K>-<組>.json）。良い枠を選んでいるので、次の期間では下がるのがふつう。最後の評価では、この決まりをそのまま当てはめる。
出力は reports/地方の予想の作り直し/08-購入率と点数ごとの成績.md と data/rate-grid-K<K>-<組>.parquet（--final のときは 10-最後の評価-券種ごと.md）。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

RATES = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.00)
#: 券種ごとの決まりを選ぶときの、購入率の線の範囲（日常的に買い目が出る範囲）。
RULE_RATES = (0.05, 0.10, 0.15, 0.20, 0.30)
POINTS = {"単勝": (1, 2), "複勝": (1, 2), "枠連": (1, 3), "馬連": (1, 3, 5, 10), "ワイド": (1, 3, 5, 10), "馬単": (1, 3, 5, 10, 20), "3連複": (1, 3, 5, 10, 20), "3連単": (1, 3, 5, 10, 20)}
#: 的中の確率の下限（これより当たりにくい組は、期待値が高く見えても買わない。払戻の見込みの外れに振り回されないため）。
P_MIN = {"単勝": 0.03, "複勝": 0.10, "枠連": 0.02, "馬連": 0.01, "ワイド": 0.03, "馬単": 0.005, "3連複": 0.003, "3連単": 0.001}
HEAD = ["購入率の線", "点数", "期間", "買ったレース", "購入率", "1日の購入レース", "点数の計", "レースの的中率", "回収率", "上位5件を除いた回収率", "最大連敗", "的中の払戻の中央"]


def evaluate(done: pd.DataFrame, universe: settle.Universe) -> list[object]:
    result = settle.summary(done, universe)
    return [f"{int(result['購入レース']):,}", common.pct(result["購入率"]), f"{result['1日の購入レース']:.2f}", f"{int((done['stake'] > 0).sum()):,}",
            common.pct(result["レースの的中率"]), common.pct(result["回収率"]), common.pct(result["払戻の上位5件を除いた回収率"]), f"{int(result['最大連敗'])}",
            f"{result['的中の払戻の中央']:,.0f}" if result["的中の払戻の中央"] == result["的中の払戻の中央"] else "－"]


def load(offset: int, kind: str, period: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """買う時刻の表・候補（開催日つき・1点 100 円）・払戻・返還。"""
    table = frame.deck(offset, period)
    dates = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    cands = pd.read_parquet(common.DATA / f"cands-K{offset}-{kind}-{period}.parquet")
    cands["race_date"] = cands["race_id"].map(dates)
    cands["stake"] = 100
    return table, cands, frame.payouts(), frame.refunds(table)


def ticket_frame(cands: pd.DataFrame, ticket: str, pay: pd.DataFrame, gone: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """1つの券種の候補を精算して、レースの中の期待値の順（order）と、レースでいちばん高い期待値（best）を付ける。"""
    one = cands[(cands["ticket"] == ticket) & (cands["p"] >= P_MIN[ticket])].copy()
    if one.empty:
        return one, pd.Series(dtype=float)
    one["order"] = one.groupby("race_id")["ev"].rank(ascending=False, method="first")
    best = one.groupby("race_id")["ev"].max()
    done = settle.settle(one, pay, gone)
    done["order"] = one["order"].to_numpy()
    done["race_date"] = one["race_date"].to_numpy()
    done["best"] = done["race_id"].map(best)
    return done, best


def choose_rules(grid: pd.DataFrame) -> dict[str, dict[str, float]]:
    """券種ごとに、作る期間と選ぶ期間の回収率の低いほうがいちばん高い（購入率の線・点数）を1つ選ぶ。"""
    pool = grid[(grid["floor"] == 0.0) & grid["rate"].isin(RULE_RATES)]
    wide = pool.pivot_table(index=["ticket", "rate", "line", "points"], columns="period", values="回収率").dropna()
    wide["worst"] = wide[["作る", "選ぶ"]].min(axis=1)
    rules = {}
    for ticket, group in wide.reset_index().groupby("ticket"):
        top = group.sort_values(["worst", "rate"], ascending=[False, False]).iloc[0]
        rules[ticket] = {"rate": float(top["rate"]), "line": float(top["line"]), "points": int(top["points"]), "作る": float(top["作る"]), "選ぶ": float(top["選ぶ"])}
    return rules


def grid_run(offset: int, kind: str) -> None:
    table, cands, pay, gone = load(offset, kind, "作る＋選ぶ")
    universes = {period: frame.universe(table[frame.period_mask(table["race_date"], period)]) for period in ("作る", "選ぶ")}
    out = [f"# 購入率と点数ごとの成績（発走 {offset} 分前・予想 {kind}）", "",
           "券種ごとに、期待値の高いレースから順に買う。購入率の線は作る期間で決め、選ぶ期間にはそのまま当てはめた。1点 100 円。最後の評価の期間（2026-04〜）は含めていない。", ""]
    records = []
    for ticket in settle.TICKETS:
        done, best = ticket_frame(cands, ticket, pay, gone)
        if done.empty:
            continue
        build_best = best.reindex(universes["作る"].races["race_id"]).fillna(0.0)
        rows = []
        for rate in RATES:
            line = 0.0 if rate >= 1.0 else float(np.quantile(build_best, 1.0 - rate))
            for points in POINTS[ticket]:
                for floor in (0.0, 1.0):
                    chosen = done[(done["best"] >= line) & (done["order"] <= points) & (done["ev"] >= floor)]
                    for period in ("作る", "選ぶ"):
                        part = chosen[frame.period_mask(chosen["race_date"], period)]
                        if part.empty:
                            continue
                        name = f"{rate:.0%}（期待値 {line:.2f} 以上）" + ("・1.0 未満の組は買わない" if floor else "")
                        rows.append([name, points, period, *evaluate(part, universes[period])])
                        records.append({"ticket": ticket, "rate": rate, "line": line, "points": points, "floor": floor, "period": period, **settle.summary(part, universes[period])})
        out += [f"## {ticket}（的中の確率 {P_MIN[ticket]:.1%} 以上の組だけ）", "", common.table(HEAD, rows), ""]
    grid = pd.DataFrame(records)
    grid.to_parquet(common.DATA / f"rate-grid-K{offset}-{kind}.parquet", index=False)
    rules = choose_rules(grid)
    (common.DATA / f"ticket-rules-K{offset}-{kind}.json").write_text(json.dumps(rules, ensure_ascii=False, indent=1), encoding="utf-8")
    rule_rows = [[ticket, f"{rule['rate']:.0%}（期待値 {rule['line']:.2f} 以上）", rule["points"], common.pct(rule["作る"]), common.pct(rule["選ぶ"])] for ticket, rule in rules.items()]
    out[4:4] = ["## 券種ごとに1つ選んだ決まり（最後の評価にそのまま持っていく）", "",
                f"購入率 {RULE_RATES[0]:.0%}〜{RULE_RATES[-1]:.0%} の線のうち、作る期間と選ぶ期間の回収率の低いほうがいちばん高いものを、券種ごとにコードで選んだ。"
                "たくさんの枠からいちばん良いものを選んでいるので、次の期間ではこれより下がるのがふつう。", "",
                common.table(["券種", "購入率の線", "点数", "作る期間の回収率", "選ぶ期間の回収率"], rule_rows), ""]
    (common.REPORTS / "08-購入率と点数ごとの成績.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    view = grid[(grid["floor"] == 0.0)].pivot_table(index=["ticket", "points", "rate"], columns="period", values="回収率")
    print(view.round(3).to_string())
    print(common.table(["券種", "購入率の線", "点数", "作る期間の回収率", "選ぶ期間の回収率"], rule_rows))


def final_run(offset: int, kind: str) -> None:
    """決めてある券種ごとの決まりを、最後の評価の期間と、だれも見ていない期間に当てはめる。"""
    with open(common.DATA / "final-access.log", "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} a15_rate_grid.py K={offset}\n")
    rules = json.loads((common.DATA / f"ticket-rules-K{offset}-{kind}.json").read_text(encoding="utf-8"))
    table, cands, pay, gone = load(offset, kind, "最後")
    head = ["券種", "決まり", "期間", "買ったレース", "購入率", "1日の購入レース", "点数の計", "レースの的中率", "回収率", "上位5件を除いた回収率", "最大連敗", "的中の払戻の中央", "回収率の 95% の幅",
            "作る期間の回収率", "選ぶ期間の回収率"]
    rows = []
    for ticket in settle.TICKETS:
        if ticket not in rules:
            continue
        rule = rules[ticket]
        done, _ = ticket_frame(cands, ticket, pay, gone)
        chosen = done[(done["best"] >= rule["line"]) & (done["order"] <= rule["points"])]
        for period in ("最後", "だれも見ていない"):
            part_table = table[frame.period_mask(table["race_date"], period)]
            part = chosen[frame.period_mask(chosen["race_date"], period)]
            if part_table.empty or part.empty:
                continue
            universe = frame.universe(part_table)
            edges = settle.interval(settle.day_frame(part, universe))
            rows.append([ticket, f"購入率 {rule['rate']:.0%} の線（期待値 {rule['line']:.2f} 以上）・{rule['points']} 点", period, *evaluate(part, universe),
                         "〜".join(common.pct(edge, 0) for edge in edges), common.pct(rule["作る"]), common.pct(rule["選ぶ"])])
    out = [f"# 最後の評価: 券種ごとの決まり（発走 {offset} 分前・予想 {kind}）", "",
           "作る期間と選ぶ期間で券種ごとに1つ決めた決まり（08-購入率と点数ごとの成績.md）を、そのまま当てはめた。1点 100 円・払戻は確定の値。", "",
           common.table(head, rows), ""]
    (common.REPORTS / "10-最後の評価-券種ごと.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def main() -> None:
    common.lower_priority()
    offset, kind = int(sys.argv[1]), sys.argv[2]
    if "--final" in sys.argv:
        final_run(offset, kind)
    else:
        grid_run(offset, kind)


if __name__ == "__main__":
    main()
