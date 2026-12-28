"""有力候補の写しだけを使って、保存済みの買い目を1点も違わずに作り直せるかを確かめる。

    n30_replay.py 指紋             … 写しのファイルが、一覧の大きさ・指紋と同じか
    n30_replay.py 軽い             … 学び直しなし。残したモデル → 1段目の予想 → 2段目 → 組の表 → 判断 → 買い目の表6つ（作る・選ぶ・最後 × 14分前・12分前）
    n30_replay.py 重い [種 …]      … 確定した出走の表 → 材料の表、材料の表 → 1段目の学び直し。まだ残していないモデルは、ここで残す

どの段も、保存済みのものと違うところがあれば、違いの数を出して終わりの番号を 1 にする。結果は 有力候補/確かめの記録.md に書き足す。
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import runs
import backtest
import base
import common
import evaluate_final as last
import kept
import kept_models
import money
import n03_features
import n04_ability
import pipeline
import saved

KEYS = ["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence"]
#: 期間のまとまり → （買い目の表の期間, 2段目を作り始める月）。2段目は月ごとに「その月より前の全部」で学ぶので、始める月を遅くしても答えは変わらない。
SOURCES = {"作る＋選ぶ": (("作る", "選ぶ"), "2024-01"), "最後": (("最後",), "2026-04")}
SAME = "同じ"


def compare(name: str, old: pd.DataFrame, now: pd.DataFrame) -> str:
    """2つの表が、行の順・値まで同じか。違えば、どこがどれだけ違うか。"""
    try:
        pd.testing.assert_frame_equal(old.reset_index(drop=True), now.reset_index(drop=True), check_exact=True)
        return f"{name}: {SAME}（{len(now):,} 行）"
    except AssertionError as error:
        if list(old.columns) != list(now.columns) or len(old) != len(now):
            return f"{name}: 違う（行 {len(old):,} → {len(now):,}・列の違い {sorted(set(old.columns) ^ set(now.columns))}）"
        numbers = [column for column in old.columns if old[column].dtype.kind == "f"]
        gap = max((float(np.nanmax(np.abs(old[column].to_numpy() - now[column].to_numpy()))) for column in numbers), default=0.0)
        return f"{name}: 違う（数の列のいちばん大きな差 {gap:.3g}・{str(error).splitlines()[0]}）"


def same_bets(period: str, minutes: int, main: tuple[pd.DataFrame, pd.DataFrame], backup: tuple[pd.DataFrame, pd.DataFrame], book: money.Book) -> list[str]:
    """判断を作り直し、買い目の表・作れなかったレース・見送りの理由を、保存済みのものと比べる。"""
    made, missing = backtest.decisions(period, *main, book, backup=backup)
    horses, whole = (last.missing_from(table, spare) for table, spare in zip(main, backup))
    tail, now = f"{base.BANEI}-{period}-K{minutes}", saved.table(made, horses, whole)
    old = pd.read_parquet(base.DATA / f"bets-{tail}.parquet")
    lost = len(old.merge(now, on=KEYS, how="outer", indicator=True).query("_merge != 'both'"))
    lines = [compare(f"買い目 {period} {minutes}分前（違う買い目 {lost} 点）", old, now)]
    for title, name, some in (("作れなかったレース", "missing", missing), ("見送りの理由", "skips", saved.skipped(made))):
        kept_one = json.loads((base.DATA / f"{name}-{tail}.json").read_text(encoding="utf-8"))
        lines.append(f"{title} {period} {minutes}分前: {SAME}（{len(some):,} レース）" if kept_one == some else f"{title} {period} {minutes}分前: 違う（{sum(kept_one.get(race) != some.get(race) for race in kept_one.keys() | some.keys())} レース）")
    return lines


def middle(source: str, minutes: int, tables: tuple[pd.DataFrame, pd.DataFrame], first: str) -> list[str]:
    """2段目を通した馬の表・混ぜた組の表・2段目の重み。残していなければ、ここで残す（最後の期間の表と、重みは、決めた方式の計算では残していなかった）。"""
    tail, lines = f"{'-最後' if source == '最後' else ''}{'' if minutes == last.MINUTES else f'-K{minutes}'}", []
    weights = kept_models.weights(source, minutes, last.SEEDS, first)
    for title, name, table in (("馬の表", f"main-mix{tail}-horses", tables[0]), ("組の表", f"cand-main-mix{tail}", tables[1]), ("2段目の重み", f"weights{tail}", weights)):
        path = runs.DATA / f"{name}.parquet"
        if not path.exists():
            table.to_parquet(path, index=False)
            lines.append(f"{title} {source} {minutes}分前: 残した（{len(table):,} 行）")
            continue
        old = pd.read_parquet(path)
        lines.append(compare(f"{title} {source} {minutes}分前", old, table[list(old.columns)]))
    return lines


def light() -> list[str]:
    lines, book = [], money.Book.read()
    for source, (periods, first) in SOURCES.items():
        table, names = n04_ability.load(source)
        for seed in last.SEEDS:
            name = f"1段目の予想 {source} 種{seed}（残したモデルから）"
            lines.append(compare(name, pd.read_parquet(runs.DATA / f"ability-{seed}{'-最後' if source == '最後' else ''}.parquet"), kept_models.ability(table, names, source, seed)) if kept_models.complete(source, seed) else f"{name}: モデルをまだ残していない（重い段で残す）")
        backup = pipeline.blind_backup(source, last.SEEDS, first)
        for minutes in (last.MINUTES, last.SECOND):
            tables = pipeline.tables(source, minutes, last.SEEDS, first)[last.FORM]
            lines += middle(source, minutes, tables, first)
            for period in periods:
                lines += same_bets(period, minutes, tables, backup, book)
    return lines


def materials(source: str) -> str:
    """材料の表を、確定した出走の表から作り直して比べる。書き出しは仮の置き場にして、終わったら消す。"""
    name = f"features{'-最後' if source == '最後' else ''}.parquet"
    with tempfile.TemporaryDirectory() as folder:
        runs.DATA = Path(folder)
        try:
            n03_features.make(source)
            now, groups = pd.read_parquet(runs.DATA / name), (runs.DATA / "groups.json").read_text(encoding="utf-8")
        finally:
            runs.DATA = kept.MINE
    line = compare(f"材料の表 {source}", pd.read_parquet(runs.DATA / name), now)
    return line if groups == (runs.DATA / "groups.json").read_text(encoding="utf-8") else f"{line}・材料の名前の一覧: 違う"


def learned(source: str, seed: int) -> list[str]:
    """区切りごとに学び直す。学び直したモデルの予想を保存済みのものと比べ、モデルは残す（もう残してあれば、中身も比べる）。"""
    table, names = n04_ability.load(source)
    whole = pd.read_parquet(runs.DATA / f"ability-{seed}{'-最後' if source == '最後' else ''}.parquet")
    lines = []
    for first, end in n04_ability.folds(source):
        models = kept_models.learn(table, names, first, seed)
        races = set(table.loc[(table["date"] >= first) & (table["date"] < end), "race_id"])
        found = kept_models.keep(models, first, seed)
        changed = kept_models.really_changed(found, table, names, first, seed)
        inside = f"違う {changed}" if changed else f"{SAME}（行ごとに数えたもの {found}）" if found else SAME
        line = compare(f"学び直し {source} 種{seed} {first} の区切り", whole[whole["race_id"].isin(races)], kept_models.scores(table, names, first, end, models))
        lines.append(f"{line}・モデルの中身: {inside}")
        print(lines[-1], flush=True)
    return lines


def heavy(seeds: list[int]) -> list[str]:
    lines = [materials(source) for source in SOURCES]
    print(*lines, sep="\n", flush=True)
    return lines + [line for seed in seeds for source in SOURCES for line in learned(source, seed)]


def marks() -> list[str]:
    """一覧との突き合わせ。研究の側の同じファイルが、写したあとに変わっているかも出す（変わっていても、写しには関係しない）。"""
    listed, now = (table.set_index("置き場")["sha256"] for table in (pd.read_csv(kept.ROOT / kept.LIST, encoding="utf-8-sig"), kept.listing()))
    broken = [name for name in listed.index if now.get(name) != listed[name]]
    lines = [f"指紋: {SAME}（{len(listed)} ファイル）" if not broken else f"指紋: 違う {broken}"]
    extra = sorted(set(now.index) - set(listed.index))
    if extra:
        lines.append(f"一覧に無いファイル {len(extra)}: {extra[:5]}（足したあとなら n29_keep.py 一覧 を流す）")
    if kept.ROOT != base.PROJECT:
        moved = [name for name in listed.index if (base.PROJECT / name).exists() and kept.fingerprint(base.PROJECT / name) != listed[name]]
        lines.append(f"参考: 研究の側で、写したあとに変わったファイル {len(moved)} {moved[:8]}")
    return lines


def main() -> None:
    common.lower_priority()
    step = sys.argv[1]
    kept.use()
    started = time.perf_counter()
    lines = marks() if step == "指紋" else light() if step == "軽い" else heavy([int(name) for name in sys.argv[2:]] or last.SEEDS)
    bad = [line for line in lines if ": 違う" in line]
    head = f"## {datetime.now():%Y-%m-%d %H:%M} {' '.join(sys.argv[1:])}（{'写しの中のコード' if kept.ROOT == base.PROJECT else '今のコード'}・{(time.perf_counter() - started) / 60:.1f} 分）: {'違いあり' if bad else '全部同じ'}"
    with (kept.ROOT / "確かめの記録.md").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join([head, "", *[f"- {line}" for line in lines], "", ""]))
    print(head, *lines, sep="\n", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
