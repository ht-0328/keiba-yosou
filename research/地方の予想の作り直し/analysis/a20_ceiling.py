"""回収率が頭打ちになる原因を、数字に分ける（単勝。作る期間と選ぶ期間）。

    uv run python "research/地方の予想の作り直し/analysis/a20_ceiling.py" 12

利益が消える場所を4つに分けて数える。
1. 控除（売上のうち払い戻されない分）: 確定の単勝オッズの逆数の合計から出す。120% に要る「市場より何倍当たるか」もここから決まる。
2. 予想が市場に足せる情報の量: 勝ち馬の当たり具合（対数尤度）を、買う時刻の市場・買う時刻の予想・確定の市場・確定オッズを知っていた予想 で並べる。
3. 選び取りの偏り: 予想が「割安」と言う馬ほど、予想のほうが外れている。見込みの期待値と、買う時刻のオッズのまま払われたとした実際の戻りを比べる。
4. 締め切りまでのオッズの下がり: 割安と見た馬ほど、買ったあとに売れてオッズが下がる。買う時刻のオッズの戻りと、確定の払戻の戻りを比べる。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/21-頭打ちの原因.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import frame  # noqa: E402

EDGES = [0.0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 2.0, 99.0]
TARGETS = (1.0, 1.2, 1.5, 2.0)


def prepare(table: pd.DataFrame) -> pd.DataFrame:
    table["pw"] = frame.normalize_in_race(table, "won_full")
    table["ev_now"] = table["pw"] * table["win"]
    table["ev"] = table["ev_now"] * np.exp(table["drift_full"].clip(-1.5, 1.5))
    final = (1.0 / table["final_odds"]).where(table["ran"])
    table["book_final"] = final.groupby(table["race_id"]).transform("sum")
    table["p_final"] = final / table["book_final"]
    table["paid"] = table["win_payout"].fillna(0.0) / 100.0                         # 確定の払戻（1 円あたり）
    table["paid_at_buy"] = np.where(table["won"] == 1, table["win"], 0.0)            # 買う時刻のオッズのまま払われたとしたら
    table["moved"] = table["final_odds"] / table["win"]
    return table


def log_likelihood(part: pd.DataFrame, name: str) -> float:
    winners = part[(part["won"] == 1) & part["ran"]]
    return float(np.log(winners[name].clip(lower=1e-6)).mean())


def band_rows(part: pd.DataFrame, name: str) -> list[list[object]]:
    ran = part[part["ran"]]
    rows = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        band = ran[(ran[name] >= low) & (ran[name] < high)]
        if band.empty:
            continue
        rows.append([f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜", f"{len(band):,}", common.pct(len(band) / len(ran)), f"{band[name].mean():.2f}",
                     common.pct(band["paid_at_buy"].mean()), common.pct(band["paid"].mean()), f"{band['moved'].median():.2f}", common.pct((band["won"] == 1).mean()),
                     common.pct(band["pw"].mean()), common.pct(band["p_final"].mean())])
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    table = prepare(frame.deck(offset, "作る＋選ぶ"))
    teacher_path = common.DATA / "teacher.parquet"
    if teacher_path.exists():
        teacher = pd.read_parquet(teacher_path).rename(columns={"pw": "pw_teacher", "ev": "ev_teacher"})
        table = table.merge(teacher, on=["race_id", "horse_no"], how="left")
        table["pw_teacher"] = frame.normalize_in_race(table.assign(pw_teacher=table["pw_teacher"].fillna(1e-6)), "pw_teacher")
    out = [f"# 回収率が頭打ちになる原因（単勝・発走 {offset} 分前）", "",
           "買う時刻の予想（材料の組 full）の単勝について、利益がどこで消えるかを分けて数えた。最後の評価の期間（2026-04〜）は含めていない。", ""]
    for period in ("作る", "選ぶ"):
        part = table[frame.period_mask(table["race_date"], period)]
        races = part.drop_duplicates("race_id")
        back = float((1.0 / races["book_final"]).median())
        flat = float(part.loc[part["ran"], "paid"].mean())
        out += [f"## {period}期間（{len(races):,} レース）", "", "### 1. 控除", "",
                f"- 確定の単勝オッズから出した払戻率（レースの中央）: {common.pct(back)}。全部の馬を同じ額ずつ買ったときの回収率: {common.pct(flat)}。",
                "- 目標の回収率に届くには、買った馬が「確定の市場の確率の何倍」当たらなければならないか: "
                + "・".join(f"{target:.0%} には {target / back:.2f} 倍" for target in TARGETS) + "。", ""]
        ladder = [["買う時刻の市場", f"{log_likelihood(part, 'm_prob'):.4f}"], ["買う時刻の予想（full）", f"{log_likelihood(part, 'pw'):.4f}"],
                  ["確定の市場", f"{log_likelihood(part[part['p_final'].notna()], 'p_final'):.4f}"]]
        if "pw_teacher" in part:
            ladder.append(["確定オッズを知っていた予想（上限）", f"{log_likelihood(part, 'pw_teacher'):.4f}"])
        out += ["### 2. 予想が市場に足せる情報の量（勝ち馬の対数尤度。高いほど良い）", "", common.table(["確率の出どころ", "対数尤度"], ladder), "",
                "買う時刻の予想は買う時刻の市場には勝つが、確定の市場と同じくらい。締め切りまでに入る票が持つ情報を、予想は先取りできているだけで、上回ってはいない。", ""]
        head = ["見込みの期待値の帯", "頭数", "割合", "見込みの平均", "買う時刻のオッズで払われたら", "確定の払戻", "確定÷買う時刻（中央）", "勝率", "予想の勝つ確率", "確定の市場の確率"]
        out += ["### 3・4. 見込みと実際（期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ）", "", common.table(head, band_rows(part, "ev_now")), "",
                "- 「見込みの平均」と「買う時刻のオッズで払われたら」の差が、選び取りの偏り（割安に見える馬ほど、予想の確率が高すぎる）。",
                "- 「買う時刻のオッズで払われたら」と「確定の払戻」の差が、締め切りまでのオッズの下がり（割安に見える馬ほど、あとから売れる）。", "",
                "### オッズの下がりを先に引いた期待値（予想の勝つ確率 × 買う時刻の単勝オッズ × 予想したオッズの動き）", "", common.table(head, band_rows(part, "ev")), ""]
        if "ev_teacher" in part:
            ran = part[part["ran"] & part["ev_teacher"].notna()]
            rows = []
            for low, high in zip(EDGES[:-1], EDGES[1:]):
                band = ran[(ran["ev_teacher"] >= low) & (ran["ev_teacher"] < high)]
                if len(band):
                    rows.append([f"{low:.2f}〜{high:.2f}" if high < 99 else f"{low:.2f}〜", f"{len(band):,}", common.pct(len(band) / len(ran)), f"{band['ev_teacher'].mean():.2f}",
                                 common.pct(band["paid"].mean()), common.pct((band["won"] == 1).mean())])
            out += ["### 上限: 確定オッズを知っていた予想の期待値の帯", "", common.table(["期待値の帯", "頭数", "割合", "見込みの平均", "確定の払戻", "勝率"], rows), "",
                    "確定オッズを知っていても、見込みが 1.2 を超える馬は少なく、実際の戻りは見込みより低い。今の材料が確定の市場に足せる情報は、控除を埋めるほど無い。", ""]
    (common.REPORTS / "21-頭打ちの原因.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
