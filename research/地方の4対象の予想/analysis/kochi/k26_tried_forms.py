"""改善研究で比べた形を全部、同じ物差しで数えて残す（良くないものも消さない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k26_tried_forms.py" 14
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k26_tried_forms.py" まとめ

分（14・12・20）ごとに data/改善/試した形-K<K>.csv を書き、「まとめ」で 試した方式-改善.csv と 改善-形の比べ.md を書く。
「作る」だけで選んだらどうなっていたか（期間どうしの順位の相関・上位の形のその後）も出す。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import cases as case_table  # noqa: E402
import catalog  # noqa: E402
import common  # noqa: E402
import informed  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seen_periods  # noqa: E402
import tally  # noqa: E402

MINUTES = (14, 12, 20)
LATE = "2025-07-01"          # 18か月（2025-07〜2026-12）の初日
SAME = "決めた方式"


def measure(minutes: int) -> pd.DataFrame:
    table = tally.load(minutes)
    scales = [informed.scale(table), tally.Scale(dict.fromkeys(case_table.TICKETS, 1.0))]
    rows = []
    for number, (name, (group, form)) in enumerate(catalog.everything().items(), 1):
        done = tally.run(table, form, scales)
        found = tally.by_period(done)
        late = tally.figures(done[done["date"] >= LATE])
        whole = found["全部"]
        rows.append(tally.flat(name, found, まとまり=group, 分前=minutes) | {"18か月の的中率": round(late["的中率"], 4), "18か月の回収率": round(late["回収率"], 4), "赤字の的中の割合": round(whole["赤字の的中"], 4),
                                                                "最大連敗": whole["最大連敗"], "最大の落ち込み（円）": round(whole["最大の落ち込み"])})
        if number % 100 == 0:
            print(f"K{minutes}: {number} 形", flush=True)
    return pd.DataFrame(rows)


def path_of(minutes: int) -> Path:
    return seen_periods.WORK / f"試した形-K{minutes}.csv"


def later(rows: pd.DataFrame, by: str, count: int) -> list[str]:
    """「作る」の ``by`` で上から ``count`` 個を選んだとき、その後の期間の回収率の平均。"""
    top = rows.sort_values(by, ascending=False).head(count)
    return [f"{count}", *[f"{top[f'{period}の回収率'].mean():.0%}" for period in seen_periods.PERIODS], f"{top['選ぶの5件除く'].mean():.0%}・{top['最後の5件除く'].mean():.0%}", f"{(np.minimum(top['選ぶの回収率'], top['最後の回収率']) > 1).mean():.0%}"]


def selection(rows: pd.DataFrame) -> list[str]:
    """「作る」だけで選んだらどうなっていたか。"""
    lines = ["## 「作る」だけで選んだら、その後どうだったか（14分前）", "", "形の順位が期間どうしで似ているほど、「作る」で選ぶ意味がある。", ""]
    ranks = rows[[f"{period}の回収率" for period in seen_periods.PERIODS]].corr(method="spearman")
    lines += [f"- 順位の相関（全部の {len(rows)} 形）: 作る と 選ぶ {ranks.iloc[0, 1]:.2f}、作る と 最後 {ranks.iloc[0, 2]:.2f}、選ぶ と 最後 {ranks.iloc[1, 2]:.2f}", ""]
    head = ["上から何個", "作る", "選ぶ", "最後", "上位5件を除く（選ぶ・最後）", "選ぶも最後も100%超だった割合"]
    for title, by in (("回収率", "作るの回収率"), ("上位5件を除いた回収率", "作るの5件除く"), ("見込みの回収率", "作るの見込み")):
        lines += [f"### 「作る」の{title}で選んだとき（回収率の平均）", "", common.table(head, [later(rows, by, count) for count in (1, 5, 10, 20, 50, 100)]), ""]
    average = [f"{rows[f'{period}の回収率'].mean():.0%}" for period in seen_periods.PERIODS]
    return [*lines, f"全部の形の平均は 作る {average[0]}・選ぶ {average[1]}・最後 {average[2]}。", ""]


def line_of(row: pd.Series) -> list[str]:
    return [row["まとまり"], row["方式"], f"{row['点数']:.0f}", *[f"{row[f'{period}の回収率']:.0%}" for period in seen_periods.PERIODS], f"{row['全部の回収率']:.0%}（{row['全部の下']:.0%}〜{row['全部の上']:.0%}）", f"{row['全部の5件除く']:.0%}", f"{row['全部の的中率']:.0%}",
            f"{row['18か月の回収率']:.0%}", f"{row['全部の見込み']:.0%}・{row['全部の予想どおりなら']:.0%}"]


HEAD = ["まとまり", "形", "点数", "作る", "選ぶ", "最後", "3期間の合計（95%の幅）", "上位5件を除く", "的中率", "18か月", "見込み・予想どおりなら"]


def summary(rows: pd.DataFrame) -> str:
    now = rows[rows["分前"] == 14]
    lines = ["# 改善研究で比べた形（高知ファイナル）", "", f"数えた形は、買う時刻ごとに {len(now)} 個（14分前・12分前・20分前）。全部の数字は `試した方式-改善.csv`。どの期間も「もう見た期間」で、新しいデータでの結果ではない。",
             "「見込み」は、締め切りのオッズまで知っている予想（改善-見込み.md）の当たる確率 × 確定オッズ。当たりの運に左右されない代わりに、確定オッズを使うので買う時刻には分からない（形を比べる目安にだけ使う）。「予想どおりなら」は、買う時刻の予想の確率がそのまま正しいときの値。", ""]
    lines += selection(now)
    for group in now["まとまり"].unique():
        part = now[now["まとまり"] == group].sort_values("作るの回収率", ascending=False)
        lines += [f"## {group}（{len(part)} 形。「作る」の回収率の順に上から20）", "", common.table(HEAD, [line_of(row) for _, row in part.head(20).iterrows()]), ""]
    return "\n".join(lines)


def finish() -> None:
    rows = pd.concat([pd.read_csv(path_of(minutes)) for minutes in MINUTES if path_of(minutes).exists()], ignore_index=True)
    rows.to_csv(here.OUT / "試した方式-改善.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    (here.OUT / "改善-形の比べ.md").write_text(summary(rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} 行（{rows['分前'].value_counts().to_dict()}）")


def main() -> None:
    common.lower_priority()
    if sys.argv[1] == "まとめ":
        finish()
        return
    minutes = int(sys.argv[1])
    measure(minutes).to_csv(path_of(minutes), index=False, encoding="utf-8-sig", lineterminator="\n")


if __name__ == "__main__":
    main()
