"""最後の評価（2026-04-01〜12-27）を1回だけ数える。**親だけが実行する。** 先に 最後の評価/決めた方式-交流重賞.md が要る。

    python evaluate_final.py                 # 門を開けて数える
    python evaluate_final.py --again         # 方式の文書が前と同じときだけ、表を作り直す

前もって済ませておくこと: 発走前オッズ（0B41）の取り直しと b03_snapshots.py 0B41、b01_extract.py（払戻）。
学ぶのは 2025 年末まで（2026 年の「選ぶ」の分と同じモデルと係数）。材料の過去走は、当てる日の前日まで。
出力は graded/最後の評価.md。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import c13_backtest as backtest
import g_common as g
import g_export
from g_common import base, common

import final_gate
import money
import odds
import report

STEPS = ("c02_ratings.py", "c03_features.py", "c04_ability.py")


def main() -> None:
    common.lower_priority()
    final_gate.open_once(base.GRADED, "graded/evaluate_final.py", again="--again" in sys.argv)
    for step in STEPS:
        subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).with_name(step)), "最後"], check=True, stdin=subprocess.DEVNULL)
    book, races, entries = money.Book.read(), odds.races(base.GRADED, "最後"), odds.entries(base.GRADED, "最後")
    results, extra = [], []
    for moment in ("14", "12"):
        bets, marks, states, reasons = backtest.run(moment, ("最後",))
        missing = set(races["race_id"]) - set(bets["race_id"])
        g_export.save("最後", moment, bets, reasons)
        results.append(report.evaluate(f"最後・K{moment}", races, bets, book, missing))
        kinds = bets.groupby("kind").size().to_dict()
        extra += [f"- K{moment}: 断面の様子 {states.groupby('state').size().to_dict()}・通常と代替 {kinds}・買い目を作れなかったレース {sorted(missing)}"]
        extra += ["", common.table(["印", "頭数", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率", "平均人気", "平均オッズ"], backtest.mark_table(marks, set(races["race_id"]), book, entries)), "",
                  common.table(["期間・時刻", "推奨度", "レース", "的中率", "回収率", "幅"], backtest.grade_table(results[-1])), ""]
        print(report.line(results[-1]))
    g.write(g.OUT / "最後の評価.md", ["# 交流重賞の最後の評価（2026-04-01〜12-27）", "", *extra, report.markdown(results)])


if __name__ == "__main__":
    main()
