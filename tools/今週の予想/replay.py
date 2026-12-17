"""予想の再現: 過去のレースを、発走の前のある時刻（基準時刻）に見えていた値だけで予想し直す。

    uv run python tools/今週の予想/replay.py 2026121306050411 --minutes-before 10      # 発走の10分前に見えていた値で
    uv run python tools/今週の予想/replay.py 2026121306050411 --as-of 2026-12-13T15:20  # その時刻に見えていた値で

終わったレースをふつうに予想し直すと、元DB には発走のあとに届いた値（確定オッズ・着順・レース後の馬体重・あとの断面のオッズ）が入っているので、
発走の前の予想と同じにならない。この道具は、接続に基準時刻を入れて（``共通.as_of_view.AsOfView``）、その時刻までに発表されたオッズ・馬体重・
天候馬場状態・出走取消だけを見せ、まだ走っていないレースの結果・確定オッズ・払戻を見えなくしてから、今週の予想と同じ部品（``RaceForecaster``）で
予想する。時点（木曜・前日・当日）も、その時刻に見えていた情報から選ぶ。
元DB の行には受け取った時刻が無いので、発表時刻で絞る（発表時刻による近似）。馬・騎手のマスタと学習済みモデルは、いまのもの
（モデルを学習した時期は、ここでは変えない）。
結果は ``reports/予想の再現/<基準時刻>/<開催日>/<rid>.json``（全頭の予想根拠は同じ場所の ``<rid>.md``）に書く。ふだんの予想
（``reports/今週の予想/``）と通知の記録には触らない（回顧・買う計画・財布も書かない）。結果の ``inputs`` に、基準時刻と、各入力の発表時刻が入る。
スピード指数のとっておきも、ふだんの置き場所（``reports/能力指数/cache/``。通知が使う）とは別の ``reports/予想の再現/能力指数/`` に作る
（基準時刻に見えていた成績で作るので、ふだんのものと中身が違う）。事実表とスピード指数を作るので、1レースに数分かかる。
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0])]

from 共通 import cli, db  # noqa: E402
from 共通.as_of_view import AsOfView  # noqa: E402
from 共通.render import Table  # noqa: E402

from 今週の予想.forecast_store import ForecastStore  # noqa: E402
from 今週の予想.forecast_table import ForecastTable  # noqa: E402
from 今週の予想.model_folders import DEFAULT_FAVORITE_MODELS, DEFAULT_HIGH_PAYOUT_MODELS, DEFAULT_MODELS  # noqa: E402
from 今週の予想.own_view_store import OwnViewStore  # noqa: E402
from 今週の予想.race_forecaster import RaceForecaster  # noqa: E402
from 今週の予想.replay_time import ReplayTime  # noqa: E402
from 今週の予想.typed_forecast import TypedForecast  # noqa: E402

#: 結果を書く場所（ふだんの予想の置き場所とは分ける）。
REPLAY_FOLDER = HERE.parents[1] / "reports" / "予想の再現"
#: スピード指数のとっておきを作る場所（結果を書く場所の下。ふだんのとっておきを書き換えない）。
FIGURE_FOLDER = "能力指数"


def main(args) -> None:
    as_of = ReplayTime(args.db).of(args.rid, args.as_of, args.minutes_before)
    folder = Path(args.out_dir) / f"{as_of:%Y%m%dT%H%M}"
    store = ForecastStore(folder)
    forecaster = RaceForecaster(args.models, args.favorite_models, figure_cache=Path(args.out_dir) / FIGURE_FOLDER,
                                high_payout_models=args.high_payout_models, own_views=OwnViewStore(folder))
    with db.open_db(args.db) as con:
        view = AsOfView(con, as_of).install()
        print(f"基準時刻 {as_of:%Y-%m-%d %H:%M} に見えていた値で予想します（{view.summary()}）", file=sys.stderr, flush=True)
        forecast = forecaster.forecast(con, args.rid)
    path = store.save(forecast)
    typed = TypedForecast.of(forecast)
    summary = Table(["項目", "中身"], [["基準時刻", f"{as_of:%Y-%m-%d %H:%M}"], ["時点", forecast["timing"]], ["型", typed.type_line()],
                                     ["買い目", typed.bets.line()], *([name, value or "まだ無い"] for name, value in forecast["inputs"]["発表時刻"].items())],
                    title=f"{forecast['title']} の予想の再現")
    cli.emit([summary, ForecastTable().table(forecast)], args)
    print(f"\n保存先: {path}", file=sys.stderr)


def build_parser():
    parser = cli.build_parser(__doc__, limit=None)
    parser.add_argument("rid", help="予想し直すレースの rid（16桁）")
    parser.add_argument("--as-of", type=datetime.fromisoformat, default=None, help="基準時刻（例 2026-12-13T15:20）")
    parser.add_argument("--minutes-before", type=lambda text: timedelta(minutes=int(text)), default=None,
                        help="基準時刻を、発走の何分前にするか（例 10）。--as-of とどちらか1つ")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS, help="学習済みモデルの置き場所")
    parser.add_argument("--favorite-models", type=Path, default=DEFAULT_FAVORITE_MODELS, help="人気馬の予想の学習済みモデルの置き場所")
    parser.add_argument("--high-payout-models", type=Path, default=DEFAULT_HIGH_PAYOUT_MODELS, help="高配当の予想の学習済みモデルの置き場所")
    parser.add_argument("--out-dir", type=Path, default=REPLAY_FOLDER, help="結果を書く場所（既定: reports/予想の再現）")
    return parser


if __name__ == "__main__":
    cli.run(build_parser(), main)
