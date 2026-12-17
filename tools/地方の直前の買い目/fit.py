"""地方の直前の買い目: 2つのモデル（買う馬らしさ・単勝の戻りの見込み）と、同じオッズの馬が来た率の物差しを、学習用の表の全部で作って保存する。

    uv run python tools/地方の直前の買い目/fit.py           # reports/地方の直前の買い目/models/ に書く（2〜3分）
    uv run python tools/地方の直前の買い目/fit.py --check-seeds 200 201 202   # 別の種で学んだ組を models/別の種/種200-201-202/ に書く

``--check-seeds`` は、乱数の種だけを変えた組を別の場所に作る（本番のモデルと物差しは書き換えない）。通知は、この組でも同じレースを判断して、
本番のモデルの判断とそろったかを記録に残す（買い目には使わない。``LateSeedJudgments``）。
通知のときと同じ条件にならないレース（行の数が頭数と違う・5頭未満）は学ばない（外した数を出し、学んだ条件にも残す）。

学習用の表は、研究「地方の直前の材料で買う」の analysis/training_table.py が作る（reports/地方の直前の買い目/学習用の表.pkl）。
過去の成績の確かめ（時間の順を守って学び直す）は check.py。ここは本番用に全部の期間で学ぶだけ。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1]
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from 共通 import cli  # noqa: E402

from 地方の直前の買い目.late_columns import FEATURES, RACE_DATE, RACE_ID  # noqa: E402
from 地方の直前の買い目.late_model_store import DEFAULT_FOLDER, LateModelStore  # noqa: E402
from 地方の直前の買い目.late_models import SEEDS, LateModels  # noqa: E402
from 地方の直前の買い目.late_training_table import DEFAULT_PATH, LateTrainingTable  # noqa: E402
from 地方の直前の買い目.market_scale import MarketScale  # noqa: E402


def main(args: argparse.Namespace) -> None:
    table = LateTrainingTable(args.table)
    rows = table.load()
    seeds = tuple(args.check_seeds or SEEDS)
    models = LateModels.fit(rows, seeds)
    meta = {"学んだ日": date.today().isoformat(), "レース数": int(rows[RACE_ID].nunique()), "頭数": int(len(rows)),
            "最初の開催日": f"{rows[RACE_DATE].min():%Y-%m-%d}", "最後の開催日": f"{rows[RACE_DATE].max():%Y-%m-%d}",
            "特徴量": list(FEATURES), "種": list(seeds), "外したレース": table.excluded()}
    store = LateModelStore(args.out)
    folder = _save(store, models, meta, rows, args.check_seeds)
    print(f"書きました: {folder}（{meta['レース数']:,} レース・{meta['最初の開催日']}〜{meta['最後の開催日']}・外したレース {meta['外したレース']}）")


def _save(store: LateModelStore, models: LateModels, meta: dict, rows, check_seeds: list[int] | None) -> Path:
    """本番のモデルは物差しと一緒に書く。別の種の組は、別の場所にモデルだけを書く（物差しは本番のものを使う）。"""
    if check_seeds:
        return store.check_store("種" + "-".join(str(seed) for seed in check_seeds)).save(models, meta)
    folder = store.save(models, meta)
    store.save_scale(MarketScale.fit(rows))
    return folder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--table", type=Path, default=DEFAULT_PATH, help=f"学習用の表（既定: {DEFAULT_PATH}）")
    parser.add_argument("--out", type=Path, default=DEFAULT_FOLDER, help=f"モデルを書くフォルダ（既定: {DEFAULT_FOLDER}）")
    parser.add_argument("--check-seeds", type=int, nargs="+", default=None, metavar="種",
                        help="別の種で学んだ組を作る（本番のモデルは書き換えず、<out>/別の種/ の下に書く。判断がそろうかを比べるためのもの）")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
