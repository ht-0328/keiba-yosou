"""「累計 − 今回の値」の書き方の見張り（``src``・``tools``・``research`` の全部の .py が対象）。

前の行までの合計をこの書き方で作ると、今回の値が小数のとき、足してから引く丸めの誤差（1e-14〜1e-17）に今回の結果が残る。
木のモデルやレースの中の順位は、この小さな違いも読むので、予想するときには分からない結果が材料に混ざる。
小数の合計は「累計を1行ずらす」（``cumsum`` のあと、同じ鍵で ``shift(1)``）で作る。

数（0 と 1 の合計）は誤差が出ないので、この書き方のままでよい。残してよいファイルは、箇所の数と理由を ``ALLOWED`` に書く。
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

_COUNT = "足しているのは数（0 と 1 の合計）なので、引いても誤差が出ない"
_KNOWN = "足しているのは発走前に分かっている値で、結果ではない"
_OWN_PACE = "そのレース自身のペースを測る値で、後のレースの過去の走としてだけ使う"
#: 残してよいファイル → （箇所の数, 理由）。
ALLOWED: dict[str, tuple[int, str]] = {
    "src/yosou/race_development/feature/early_field_comparison_features.py": (1, _KNOWN),
    "src/yosou/shared/feature/ability/race_pace.py": (2, _OWN_PACE),
    "tools/高知ファイナルの買い目/day_trend.py": (2, _COUNT),
    "tools/高知ファイナルの買い目/pair_form.py": (2, _COUNT),
    "tools/高知ファイナルの買い目/trainer_form.py": (3, _COUNT),
    "research/G1の危険な人気馬のサイン/analysis/gate_bias_features.py": (2, _COUNT),
    "research/G1の危険な人気馬のサイン/analysis/horse_history_features.py": (2, _COUNT),
    "research/WIN5で人気薄の勝ち馬を狙う/analysis/enrichment/runner_history.py": (2, _COUNT),
    "research/WIN5で人気薄の勝ち馬を狙う/analysis/enrichment/sire_going_rates.py": (1, _COUNT),
    "research/地方の4対象の予想/analysis/kochi/past_runs.py": (2, _COUNT),
    "research/地方の4対象の予想/analysis/south/materials.py": (1, _COUNT),
    "research/地方の予想の作り直し/analysis/a01_features.py": (2, f"{_COUNT}（コースの枠ごとの見込みの勝ち数だけは 1÷頭数 の合計だが、これは結果ではない）"),
    "research/既存モデルの改善/analysis/experiments/speed_figure_features.py": (1, _COUNT),
    "research/超荒れの展開と適性から大穴を当てる/analysis/enrichment/carried_weight_history.py": (1, _COUNT),
    "research/超荒れの展開と適性から大穴を当てる/analysis/scenario_forecast/prior_race_bias.py": (1, _COUNT),
    "research/近走の文の評価のことば/analysis/tendency_labels.py": (1, _COUNT),
    "research/馬の力と展開でオッズに勝つ/analysis/past_run_features.py": (2, _OWN_PACE),
    "research/馬の力と展開でオッズに勝つ/analysis/track_record_rates.py": (1, _COUNT),
    "research/高知ファイナルの高配当/analysis/distance_history.py": (1, _COUNT),
    "research/高知ファイナルの高配当/analysis/final_history.py": (1, _COUNT),
}


def _calls(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == name


def subtracted_totals(source: str) -> int:
    """累計から何かを引いている箇所の数。累計を変数に入れてから引く形も数える。累計の最高値との差（落ち込み）は数えない。"""
    nodes = list(ast.walk(ast.parse(source)))
    totals = {target.id for node in nodes if isinstance(node, ast.Assign) and _calls(node.value, "cumsum")
              for target in node.targets if isinstance(target, ast.Name)}
    return sum(1 for node in nodes if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and not _calls(node.right, "cummax")
               and (_calls(node.left, "cumsum") or isinstance(node.left, ast.Name) and node.left.id in totals))


def test_累計から今回の分を引く書き方は_理由を書いた箇所にしか無い() -> None:
    sources = {path.relative_to(ROOT): path.read_text(encoding="utf-8") for folder in ("src", "tools", "research") for path in (ROOT / folder).rglob("*.py")}
    found = {path.as_posix(): subtracted_totals(text) for path, text in sources.items() if "cumsum" in text and "tests" not in path.parts}
    found = {path: count for path, count in found.items() if count}
    assert found == {path: count for path, (count, _) in ALLOWED.items()}, (
        "小数の合計なら「累計を1行ずらす」形に直す。数の合計など残してよいものは、ALLOWED に箇所の数と理由を書く")


def test_見張りは_累計から引く形だけを数える() -> None:
    assert subtracted_totals("past = group['x'].cumsum() - frame['x']") == 1
    assert subtracted_totals("total = values.groupby(keys).cumsum()\npast = (total - values).to_numpy()") == 1
    assert subtracted_totals("past = values.groupby(keys).cumsum().groupby(keys).shift(1)") == 0
    assert subtracted_totals("money = gain.cumsum()\nfall = (money - money.cummax()).min()") == 0
