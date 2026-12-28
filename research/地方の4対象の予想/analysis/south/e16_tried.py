"""回収率の表の外で比べたもの（モデルの形・材料・足した見方・レースの区分・頑健さ）も、試した方式.csv に残す。各報告（md）の表を読んで足すだけで、計算はしない。

    python e16_tried.py
"""

from __future__ import annotations

import csv
import re
import sys

import setup

SOURCES = {          # 分類 → （報告, 中身の説明, 形の名前に使う列の数）
    "モデルの形（確定オッズ）": ("03-モデルの比べ.md", "対数尤度で比べた", 1),
    "材料": ("04-材料の効き.md", "対数尤度の差×1000（÷標準誤差）", 1),
    "レースの区分": ("06-レースの区分.md", "12分前・単勝1点・購入率30%の線。区分では選ばない", 1),
    "足した見方": ("08-足した見方の効き.md", "対数尤度の差×1000", 3),
    "頑健さ": ("13-頑健さ.md", "選んだ形を1か所だけ変えた。選び直しには使わない", 1),
}


def table_rows(name: str) -> list[dict[str, str]]:
    """報告のいちばん上の表（1行 = 列の名前 → 値）。"""
    lines = (setup.OUT / name).read_text(encoding="utf-8").splitlines()
    start = next(number for number, line in enumerate(lines) if line.startswith("|"))
    cells = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        cells.append([cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]])
    return [dict(zip(cells[0], row)) for row in cells[2:]]


def main() -> None:
    with setup.TRIED.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row[0] not in SOURCES]
    for kind, (name, note, keys) in SOURCES.items():
        for item in table_rows(name):
            title, values = " ".join(list(item.values())[:keys]), "・".join(f"{key}: {value}" for key, value in list(item.items())[keys:])
            rows.append([kind, title, "作る・選ぶ", *[""] * 7, f"{note}。{values}"])
    with setup.TRIED.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    names = {(row[0], row[1]) for row in rows[1:]}
    kinds = {kind: sum(name[0] == kind for name in names) for kind in dict.fromkeys(row[0] for row in rows[1:])}
    print(len(names), kinds)


if __name__ == "__main__":
    sys.exit(main())
