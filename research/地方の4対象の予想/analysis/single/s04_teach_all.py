"""全場で学ぶ先生（確定オッズの市場からのずれ）を、決めた方式が持っていない年の分だけ学ぶ。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s04_teach_all.py" 2020,2021,2022,2023 1,2,3 < /dev/null

学び方は south/teach.py の「all」と同じ（その年より前の年だけ・同じ材料・同じ木の数の決め方）。決めた方式の置き場には書かず、単勝の探索/models/ に書く。
"""

from __future__ import annotations

import sys
import time

import numpy as np

import places

sys.path.insert(0, str(places.HERE.parent / "south"))

import a30_teacher_full as teacher  # noqa: E402
import a36_teacher_variants as variants  # noqa: E402
import teach  # noqa: E402


def main() -> None:
    places.MODELS.mkdir(parents=True, exist_ok=True)
    years, seeds = [int(value) for value in sys.argv[1].split(",")], [int(value) for value in sys.argv[2].split(",")]
    table, features = teacher.load(until=f"{max(years)}-01-01")
    (places.MODELS / "features.txt").write_text("\n".join(features), encoding="utf-8", newline="\n")
    base_rows = int((table["year"] <= variants.BASE_YEAR).sum())
    for year in years:
        train = table[table["year"] < year]
        for seed in seeds:
            path, started = places.MODELS / f"all-{year}-s{seed}.txt", time.perf_counter()
            if path.exists():
                continue
            model = teach.fit(train, features, teach.tree_count(len(train), base_rows), seed, np.ones(len(train)))
            path.write_text(model.model_to_string(), encoding="utf-8", newline="\n")
            print(f"all-{year}-s{seed}: 学ぶ {len(train):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
