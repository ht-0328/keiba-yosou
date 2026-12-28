"""「作る」だけで選んでいたらどうなったか: 試した形を「作る」の回収率で並べて上を採ったとき、「選ぶ」でいくらになるか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k22_honest.py"

出力は kochi/22-作るだけで選んだとき.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402

NAMES = {"forms": "基本の形", "portfolio": "期待値の高い組", "pair": "2頭軸", "mix": "2頭軸の混ぜ方"}


def main() -> None:
    parts = []
    for kind, title in NAMES.items():
        table = pd.read_csv(here.DATA / f"{kind}-本命-K14.csv").assign(種類=title)
        parts.append(table.pivot_table(index=["種類", "券種", "形"], columns="期間", values=["回収率", "上位5除く"]).reset_index())
    whole = pd.concat(parts, ignore_index=True)
    make, choose, make5, choose5 = whole["回収率", "作る"], whole["回収率", "選ぶ"], whole["上位5除く", "作る"], whole["上位5除く", "選ぶ"]
    pct, rows = common.pct, []
    first = whole["種類"].isin(["基本の形", "期待値の高い組", "2頭軸"])
    for title, mask in {"全部の形": first, **{name: whole["種類"] == name for name in NAMES.values()}}.items():
        for by, score in (("回収率", make), ("上位5件を除く回収率", make5)):
            top = score[mask].nlargest(20).index
            rows.append([title, int(mask.sum()), f"「作る」の{by}の上位20", pct(make[top].mean()), pct(choose[top].mean()), pct(choose5[top].mean()), f"{(choose[top] > 1).sum()}/20", "・".join(f"{name} {count}" for name, count in whole.loc[top, "種類"].value_counts().items())])
        rows.append([title, int(mask.sum()), "全部の平均", pct(make[mask].mean()), pct(choose[mask].mean()), pct(choose5[mask].mean()), f"{(choose[mask] > 1).sum()}/{int(mask.sum())}", f"作ると選ぶの順位の相関 {scipy.stats.spearmanr(make[mask], choose[mask])[0]:+.2f}"])
    text = ["# 「作る」だけで選んでいたら（発走 14 分前・本命の予想）", "", common.table(["形の集まり", "形の数", "選び方", "作る", "選ぶ", "選ぶの、上位5件を除く", "選ぶで100%を超えた数", "中身"], rows), ""]
    (here.OUT / "22-作るだけで選んだとき.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
