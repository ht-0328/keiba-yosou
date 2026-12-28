"""作業フォルダ（並行記録/作業/）を、研究の表の写しで作る。元のファイルは読むだけ。

    run.py が最初に流す。もう写してあるファイルは写し直さない（--fresh なら作り直す）。

- 写す（ハードリンクにはしない）。作業の側で書き直しても、研究の表が変わらないようにするため。
- 更新の時刻も写す。どの対象の部品も「元の表より古ければ作り直す」で動くので、時刻が変わると、決めたモデルを学び直してしまう。
- 決めた方式の文書が元と違っていたら止める（方式を変えたら、別の方式の名前で記録する）。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import places
import common

#: 研究「地方の4対象の予想」から写すもの（置き場ごと）。
NEW = {
    "data": ("races.parquet", "entries.parquet", "payouts.parquet", "refunds.parquet", "sold.parquet", "final-単勝.parquet", "final-複勝.parquet", "final-枠連.parquet", "final-枠単.parquet", "facts-jra.parquet",
             "raw-0B41*.parquet", "notice-roughness.json"),
    "graded/data": ("features.parquet", "ability.parquet", "ability-20*.parquet", "params-*.json", "priced.parquet", "model-*.pkl"),
    "kochi/data": ("price-K*.json",),
    "banei/data": ("ability-[1-4].parquet", "ability-[1-4]-最後.parquet", "groups.json", "near.json", "pool-*.txt"),
    "south/data": ("deck-K1[24].parquet", "moves-K1[24].parquet", "raw-K1[24].parquet", "own-all+south-K1[24].parquet", "購入率の線.json"),
    "south/data/models": ("all-2026-s*.txt", "south-2026-s*.txt", "features.txt"),
    "pools/models": ("*.json",),
    "pools/data": ("deck-南関東-K1[24].npz",),
    "最後の評価": ("決めた方式-*.md",),
}
#: 前の研究から写すもの。材料（features）は、能力の予想を学ぶのに使った元の表も「学び」として残す。
OLD = {
    "data": ("ability-lgb_*.parquet", "ability-use.json", "ability-trees.json", "new-materials.parquet", "races.parquet", "features.parquet", "facts-20261226.parquet"),
    "data/chunks-late": ("snaps-*",),
}


def plan(source: Path, goal: Path, wanted: dict[str, tuple[str, ...]]) -> list[tuple[Path, Path]]:
    out = []
    for folder, names in wanted.items():
        for name in names:
            found = sorted((source / folder).glob(name))
            if not found:
                raise FileNotFoundError(f"写す元がありません: {source / folder / name}")
            out += [(path, goal / folder / path.name) for path in found]
    return out


def stamp(path: Path) -> tuple[int, int]:
    found = path.stat()
    return found.st_size, found.st_mtime_ns


def copy(pairs: list[tuple[Path, Path]], fresh: bool) -> int:
    """写した量（バイト）。もうあるものは写さない。写している間に元が書き換わったら、その写しを捨てて止まる。"""
    size = 0
    for source, goal in pairs:
        if goal.exists() and not fresh:
            continue
        goal.parent.mkdir(parents=True, exist_ok=True)
        before = stamp(source)
        shutil.copy2(source, goal)
        if stamp(source) != before:
            goal.unlink()
            raise SystemExit(f"写している間に元のファイルが書き換わりました: {source}。研究の計算が終わってから、もう一度流してください")
        size += before[0]
    return size


def same_plans(pairs: list[tuple[Path, Path]]) -> None:
    changed = [goal.name for source, goal in pairs if goal.name.startswith("決めた方式-") and source.read_bytes() != goal.read_bytes()]
    if changed:
        raise SystemExit(f"決めた方式の文書が、写したときから変わっています: {changed}。方式を変えたなら、別の方式の名前で記録してください")


def main() -> None:
    places.must_be_parallel()
    common.lower_priority()
    waiting = places.unfinished()
    if waiting:                                              # 作り直しの途中の表を写すと、古いまま残る（もうあるものは写し直さないため）
        raise SystemExit(f"最後の評価が終わっていない対象があるので、まだ写しません: {waiting}")
    pairs = plan(places.ORIGINAL, places.WORK, NEW) + plan(places.ORIGINAL_OLD, common.REPORTS, OLD)
    size = copy(pairs, "--fresh" in sys.argv)
    same_plans(pairs)
    learned = common.DATA / "features-学び.parquet"          # 2026 年の能力のモデルを学ぶ元。材料の表は、このあと新しい日まで作り直す
    if not learned.exists():
        shutil.copy2(places.ORIGINAL_OLD / "data" / "features.parquet", learned)
    print(f"作業フォルダ: {len(pairs)} ファイル・今回写した量 {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
