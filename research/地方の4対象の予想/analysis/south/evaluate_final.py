"""南関東の最後の評価（2026-04-01〜2026-12-27）。1回だけ、決めた方式を書いたあとに親が流す。

    python evaluate_final.py --open <だれが>          # 門を開けて数える。親だけが流す
    python evaluate_final.py --again <だれが>         # 途中で止まったとき。方式の文書が前と同じときだけ、もう一度通る
    python evaluate_final.py 練習                     # 門は開けない。もう数えた 2026 年 1〜3 月を、最後と同じ道すじで通す（コードの確かめ用）
- 門（final_gate.open_once）を開け、evaluate.py と同じコードに「最後」の期間を渡すだけ。形・線・時刻は chosen.py のまま変えない。
- 何も付けずに流すと、門が閉じたままなので止まる。
出力は 最後の評価/南関東.md（練習は south/15-最後の評価の練習.md）。
"""

from __future__ import annotations

import sys

import setup

import ahead
import common
import evaluate
import final_gate
import money


def main() -> None:
    common.lower_priority()
    if ahead.PRACTICE in sys.argv:
        text = evaluate.texts((ahead.PRACTICE,), ahead.PRACTICE, money.Book.read())
        (setup.OUT / "15-最後の評価の練習.md").write_text("# 最後の評価の練習（2026 年 1〜3 月を、最後と同じ道すじで）\n\n" + text + "\n", encoding="utf-8", newline="\n")
        return
    for word in ("--open", "--again"):
        if word in sys.argv:
            final_gate.open_once(setup.TARGET, sys.argv[sys.argv.index(word) + 1], again=word == "--again")
    final_gate.check(setup.TARGET)
    text = evaluate.texts(("最後",), "最後", money.Book.read())
    (final_gate.FOLDER / "南関東.md").write_text("# 最後の評価（南関東）\n\n" + text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
