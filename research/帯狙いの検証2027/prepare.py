"""入口①: 年ごとの組の表を小さい形にとっておき、合わせた確率の重みを年ごとに推定する。元DB は読まない。

    uv run python research/帯狙いの検証2027/prepare.py            # 2015〜2026年の全部（初回は1年 1分ほど）
    uv run python research/帯狙いの検証2027/prepare.py --years 2015 2016

出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/trifecta_<年>.npz``・``重み.json``。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.blend_fitter import BlendFitter  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, FIRST_YEAR, LAST_YEAR, OUT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="*", default=list(range(FIRST_YEAR, LAST_YEAR + 1)))
    args = parser.parse_args()
    weights_path = OUT / "重み.json"
    weights = json.loads(weights_path.read_text(encoding="utf-8")) if weights_path.exists() else {}
    cache, fitter = ComboYearCache(COMBOS, CACHE), BlendFitter()
    for year in args.years:
        began = time.time()
        combos = cache.load(year)
        weights[str(year)] = [round(float(value), 5) for value in fitter.fit(combos)]
        print(f"{year}: {combos.race_count} レース・{len(combos.odds):,} 組・重み {weights[str(year)]}（{time.time() - began:.0f} 秒）", flush=True)
        weights_path.write_text(json.dumps(weights, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
