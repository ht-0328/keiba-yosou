"""買う時刻での、先生の形の比べ（全場の共通・南関東の共通・重み・競馬場ごと・その平均）。

    python e09_forms.py          # terms.py で作った表（own[-<形>]-K<分>.parquet）が要る
出力は south/07-買う時刻でのモデルの比べ.md。形は「作る」で決める。
"""

from __future__ import annotations

import sys

import pandas as pd
import setup

import common
import compare
import terms

FORMS = {"all": "全場の共通", "south": "南関東の共通", "heavy": "全場・南関東を3倍に重く", "alone": "競馬場ごとに独立", "all+south": "共通と南関東の平均", "all+south+alone": "共通・南関東・競馬場ごとの平均"}


def main() -> None:
    common.lower_priority()
    rows = [compare.row(title, offset, pd.read_parquet(terms.path(offset, form)), "モデルの形（買う時刻）") for offset in (14, 12) for form, title in FORMS.items() if terms.path(offset, form).exists()]
    text = compare.table_text(rows)
    (setup.OUT / "07-買う時刻でのモデルの比べ.md").write_text("# 買う時刻でのモデルの比べ\n\n回収率の欄は「回収率（上位5件を除いた回収率・購入率）」。単勝・枠連・枠単のうち期待値が線以上の組を全部買い、当たる確率に比例して賭ける。\n\n" + text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
