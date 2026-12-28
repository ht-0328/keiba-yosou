"""並行記録の案が使う「型を入れた確率」の係数を、年ごとに1つのファイルに固定する。

    python c32_typed_models.py             # まだ無ければ書く。もうあれば、作り直した値と同じかだけを確かめる
    python c32_typed_models.py --again     # 書き直す（案の中身が変わるので、並行記録では別の方式の名前にすること）

当てる年より前のレースだけで学ぶ。2027 年の分は、2026-12-27 までで学ぶ（年が明けても学び直さない）。出力は graded/data/typed-models.json。
"""

from __future__ import annotations

import json
import sys

import c27_typed
import g_common as g
from c22_boards import Seen
from g_common import common

SAVED = g.DATA / "typed-models.json"
MOMENT, LAST_YEAR = "14", 2027          # 学ぶのは確定の単勝と着順なので、時刻は「レースが使えるか」にだけ効く


def main() -> None:
    common.lower_priority()
    found = c27_typed.models(c27_typed.graded_rows(Seen.read(MOMENT)), LAST_YEAR)
    text = json.dumps({year: model.saved() for year, model in found.items()}, ensure_ascii=False, indent=1)
    if SAVED.exists() and "--again" not in sys.argv:
        same = SAVED.read_text(encoding="utf-8") == text
        print("書いてある係数と、作り直した係数は同じ" if same else "書いてある係数と、作り直した係数が違う（ファイルは変えていない）")
        return
    SAVED.write_text(text, encoding="utf-8", newline="\n")
    print(f"{SAVED}: {', '.join(found)}")


if __name__ == "__main__":
    main()
