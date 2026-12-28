"""いまの決めた方式を「有力候補」として写し、要るファイルの一覧（大きさ・指紋）を書く。

    n29_keep.py        … まだ写していないものを写してから、一覧を作り直す
    n29_keep.py 一覧   … 一覧だけを作り直す（1段目のモデルを足したあとに流す）

もう写してあるファイルは写し直さない（研究の側があとで変わっても、写しは変えない）。確定した出走の表は、元DB の写しから1回だけ取り出して残す。
出力: banei/有力候補/（写し）・一覧.csv・一覧.md・環境.json
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import runs
import ability
import base
import common
import evaluate_final as last
import kept
import n04_ability
import strategy

PACKAGES = ("lightgbm", "numpy", "pandas", "pyarrow", "duckdb", "scipy")
USES = {"コード": "決めた方式の計算に要るコードと、python の部品の版の一覧", "方式の文書": "門を開けるときに決めた方式と、門の記録", "入る表": "レース・出走馬・払戻・返還・発売・発走前のオッズ", "途中の表": "確定した出走・材料・1段目の予想・2段目と組の表",
        "1段目のモデル": "学んだ木（区切りの初日・種・点数の種類ごと）", "払戻の見込みのモデル": "券種ごとの、世間の買い方の見積もり", "答え": "保存済みの買い目・作れなかったレース・見送りの理由"}


def wanted() -> list[Path]:
    """プロジェクトの側の、写す元。1つも無い名前があれば止まる。"""
    out = []
    for names in kept.PARTS.values():
        for name in names:
            found = sorted(base.PROJECT.glob(name))
            if not found:
                raise FileNotFoundError(f"写す元がありません: {name}")
            out += [path for path in found if path.name not in kept.LEFT_OUT]
    return out


def copy_all() -> int:
    """写した数。"""
    count = 0
    for source in wanted():
        goal = kept.ROOT / source.relative_to(base.PROJECT)
        if goal.exists():
            continue
        goal.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, goal)
        count += 1
    return count


def keep_confirmed() -> None:
    """確定した出走の表を取り出して残す（材料を作り直す段の元。8GB を超える元DB の写しが無くても作り直せるようにする）。"""
    if not kept.CONFIRMED.exists():
        kept.opened.confirm(base.BANEI)
        runs.confirmed("最後").to_parquet(kept.CONFIRMED, index=False)


def git(*words: str) -> bytes | None:
    """git の答え（読むだけ）。失敗したら None。"""
    done = subprocess.run(["git", *words], cwd=base.PROJECT, capture_output=True, stdin=subprocess.DEVNULL)
    return None if done.returncode else done.stdout


def unlike(version: str) -> list[str]:
    """写しのコードのうち、その版の中身と違うものと、その版に無いもの（改行の書き方の違いは見ない）。"""
    out = []
    for name in kept.listing().query("種類 == 'コード'")["置き場"]:
        committed = git("show", f"{version}:{name}")
        if committed is None:
            out.append(f"{name}（この版に無い）")
        elif committed.splitlines() != (kept.ROOT / name).read_bytes().splitlines():
            out.append(f"{name}（中身が違う）")
    return out


def environment(path: Path) -> dict[str, object]:
    """計算した環境。ここが変わると、学び直したモデルが、わずかに違うものになることがある。コードの版は、はじめに写した日のもの（写したファイルは写し直さないので、版もあとで変えない）。"""
    first = json.loads(path.read_text(encoding="utf-8"))["コードの版"] if path.exists() else git("rev-parse", "HEAD").decode().strip()
    return {"コードの版": first, "写しのコードのうち、この版と違うもの": unlike(first), "python": sys.version.split()[0], **{name: version(name) for name in PACKAGES}, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "学ぶときのスレッド": ability.PARAMS["num_threads"], "OS": platform.platform(), "CPU": platform.processor(),
            "元DB の写し": {"置き場": base.NV_COPY.relative_to(base.PROJECT).as_posix(), "バイト": base.NV_COPY.stat().st_size, "sha256": kept.fingerprint(base.NV_COPY)}}


def method() -> list[list[object]]:
    """決めた方式の値（コードの中の値をそのまま書き出したもの）。"""
    plan = strategy.PLAN
    lines = "・".join(f"{ticket} 当たる確率 {floor} 以上・期待値 {line} 以上・多くて {most} 点" for ticket, (floor, line, most) in plan.tickets.items())
    return [["買い方の線", lines], ["1点の金額", f"{strategy.UNIT} 円"], ["消", f"{plan.danger_rank} 番人気までで、単勝の期待値が {plan.danger_value} より低い馬"], ["推奨度の線", f"どれかが当たる見込み A {plan.strong[0]} 以上・B {plan.strong[1]} 以上・C それより低い"],
            ["買う時刻", f"主は発走 {last.MINUTES} 分前・次は {last.SECOND} 分前"], ["1段目の種", last.SEEDS], ["1段目の木の本数", n04_ability.TREES], ["1段目の学び方", ability.PARAMS], ["学び始めの日", ability.FIRST_DAY],
            ["区切り（作る・選ぶ）", "・".join(first for first, _ in n04_ability.folds())], ["区切り（最後）", "・".join(first for first, _ in runs.quarters(*base.PERIODS[base.BANEI]["最後"]))], ["2段目", "月ごとに、その月より前の全部で学び直す"], ["組の表", f"{last.FORM}（オッズを使う形と使わない形の確率の平均・期待値の積の平方根）"]]


def write_list(place: dict[str, object]) -> None:
    table = kept.listing()
    table.to_csv(kept.ROOT / kept.LIST, index=False, encoding="utf-8-sig")
    size = lambda value: f"{value / 1e6:,.1f} MB" if value >= 1e5 else f"{value / 1e3:,.1f} KB"
    kinds = [[name, len(part), size(part["バイト"].sum()), USES[name]] for name, part in ((name, table[table["種類"] == name]) for name in USES) if len(part)]
    shown = table[~table["種類"].isin(("コード", "1段目のモデル"))]
    rows = [[row.種類, row.置き場.removeprefix(f"{kept.PLACE}/"), size(row.バイト), row.sha256[:16]] for row in shown.itertuples()]
    text = ["# ばんえいの有力候補: 要るファイルの一覧", "", f"全部で {len(table)} ファイル・{size(table['バイト'].sum())}。1つずつの指紋（sha256 の全部の桁）は `{kept.LIST}`。流し方は `research/地方の4対象の予想/docs/ばんえいの有力候補の再現.md`。", "",
            common.table(["種類", "ファイル", "大きさ", "中身"], kinds), "", "## 決めた方式の値", "", common.table(["項目", "値"], method()), "", "## 計算した環境", "", common.table(["項目", "値"], [[name, value] for name, value in place.items()]), "",
            "## コードと1段目のモデルのほかのファイル", "", common.table(["種類", "置き場", "大きさ", "指紋（はじめの16桁）"], rows), ""]
    (kept.ROOT / "一覧.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print(f"{len(table)} ファイル・{size(table['バイト'].sum())}", flush=True)


def main() -> None:
    common.lower_priority()
    if kept.ROOT == base.PROJECT:
        raise SystemExit("写しの中のコードからは流さない（研究の側のコードで流してください）")
    path = kept.ROOT / "環境.json"
    if sys.argv[1:] != ["一覧"]:
        print(f"写した {copy_all()} ファイル", flush=True)
        keep_confirmed()
        path.write_text(json.dumps(environment(path), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    write_list(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
