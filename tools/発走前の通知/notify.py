"""発走前の通知: 発走の10分前に速報を取り込んで予想し、その日の馬場の傾向・印・買い目（中央はレースの型と、型ごとの印・買い目）の文に、全頭の表の画像（中央は全頭の予想根拠も）を
添えて Discord に投稿する。

    uv run python tools/発走前の通知/notify.py                       # 今日。朝の準備（出馬表・速報の取り込み・全レースの予想）のあと、発走10分前ごとに通知
    uv run python tools/発走前の通知/notify.py --date 2026-11-08     # その日
    uv run python tools/発走前の通知/notify.py --rid 2026110105041101   # そのレースだけ今すぐ（取り込み → 予想 → 投稿）
    uv run python tools/発走前の通知/notify.py --win5 --date 2026-11-08  # その日の WIN5 だけ今すぐ（取り込み → 元DB の写しで WIN5 の予想 → 投稿）
    uv run python tools/発走前の通知/notify.py --no-win5             # WIN5 を飛ばす（レースの通知だけ）
    uv run python tools/発走前の通知/notify.py --no-results          # その日の成績の投稿を飛ばす（レースの通知だけ）
    uv run python tools/発走前の通知/notify.py --no-auto-buy         # 自動購入の見張りを始めない（レースの通知だけ）
    uv run python tools/発走前の通知/notify.py --no-odds-watch       # 発走の 30 分前・20 分前のオッズを残さない（レースの通知だけ）
    uv run python tools/発走前の通知/notify.py --test                # 短い文を投稿して、ウェブフックがつながるかを確かめる
    uv run python tools/発走前の通知/notify.py --dry-run             # Discord に投稿せず標準出力に出す
    uv run python tools/発走前の通知/notify.py --no-prepare          # 朝の準備を飛ばす（週末の予想を済ませてあるとき）
    uv run python tools/発走前の通知/notify.py --no-sync             # 出馬表の取り込み（jvstore sync）だけ飛ばす
    uv run python tools/発走前の通知/notify.py --minutes 10          # 発走の何分前に始めるか（既定は設定ファイルか 10）
    uv run python tools/発走前の通知/notify.py --local               # 地方競馬（nvdata-store の速報と地方の予想モデル。型・印と、勝負のレースの買い目）

ウェブフック URL は reports/発走前の通知/設定.json（{"webhook_url": "https://discord.com/api/webhooks/…"}）か、
環境変数 KEIBA_DISCORD_WEBHOOK に置く（Git には入れない）。
同じ置き場所に bot_token.txt（ボットの合言葉だけを書いたファイル。環境変数 KEIBA_DISCORD_BOT_TOKEN でもよい）があると、通知はチャンネルに
1日1つのスレッド（「12/29（火）地方競馬」の形。中央と地方は別）を作って、その日の投稿（レースの通知・WIN5・その日の成績・失敗の知らせ）を
全部その中に出す。スレッドはその日の最初の投稿のときに作り、サーバーの持ち主（設定ファイルの thread_member_ids があればその人たち）を参加させる
（参加していないと、スレッドの中の投稿の知らせが届かない）。ボットには、そのチャンネルで「公開スレッドを作る」「メッセージを送る」権限が要る。
スレッドを作れない・スレッドに出せないときは、チャンネルにそのまま出す。設定ファイルに "day_thread": false と書くと、スレッドにしない。--test はいつもチャンネルに出す。
速報の取り込みは隣の jvdata-store（jvstore）、予想は tools/今週の予想/forecast.py を別プロセスで動かす。
地方（--local）は nvdata-store（nvstore）と地方の予想モデル（yosou.local_form_aptitude_top3 の predict）。型・印・買い目は道具「地方の直前の買い目」
（2つのモデルと物差し reports/地方の直前の買い目/models/ が要る。無ければ tools/地方の直前の買い目/fit.py で作る）。朝の全レースの予想は無く、
馬体重が届く前のレースは前日の時点（オッズだけ）で予想する。
地方の4対象（ばんえい・交流重賞・高知ファイナル・南関東）のレースは、研究「地方の4対象の予想」の決めた方式の判断（印・買い目・推奨度・根拠）を、これまでの予想と同時に
別のプロセスで作り（research/地方の4対象の予想/analysis/live/decide.py）、通知の文をその判断のものに差し替える（これまでの文と画像は出さない。これまでの予想は記録に残すだけ。ただし、ばんえいの予想の3連単の推奨買目は、4対象の通知に添える）。
朝の準備の最後に、その表とモデルを前の日までのレースで作り直し（同じフォルダの prepare.py。10〜15 分）、その日の成績には、通知した買い目の精算（results.py）を足す。
判断と通知の文は reports/発走前の通知/地方4対象/<開催日>/、出力は reports/発走前の通知/logs/地方4対象-<開催日>.log。判断を作れなかったレースは、これまでの文に注意書きを添えて出す。
中央の朝の全レースの予想（見立てを作って保存し、発走前の予想は読むだけで済ませる）は、最初に通知するレースの取り込みの4分前で打ち切る
（その時刻を過ぎて起動したら始めない）。打ち切ったレースは、通知と通知の間の空いた時間（次の通知の取り込みまで4分以上あるとき）に、
発走の早い順に1レースずつ先に予想して見立てを作っておく（裏で WIN5 を予想している間は始めない）。それでも間に合わなかったレースは、
そのレースの通知のときに予想する（見立てもそこで作るので、1レース1分ほど延びる）。
通知は起動したらプロセスの優先度を「通常」に上げる（タスクスケジューラのタスクは「通常以下」で始まり、ほかのアプリやバッテリーの節電で予想が後回しにされて発走に間に合わないことがあったため。あとから始める予想と取り込みのプロセスも「通常」で動く）。
取り込みと予想に 1〜2分かかるので、通知は発走の 8〜9分前に届く。
中央は、WIN5 のある日（元DB に速報の WIN5 0B51 がある日。無ければ朝に1回だけ jvstore rt で取り込んで探す）に、1レース目の発走の 25分前
（設定ファイルの win5_minutes_before で変えられる）に、速報の WIN5 と対象レースのオッズを取り込んで元DB の写しを作り（合わせて 20 秒ほど）、
WIN5 の予想（予想「近走と適性からWIN5の買い目を決める」の predict。3〜6分）は写しに向けて裏の処理で動かす。レースの通知は待たずに続け、
予想が終わったら、買う／見送り・買い目・当たる確率・日の期待値を投稿する（1レース目の発走の 15〜20分前に届く。発走時刻までに終わらなければ投稿せずに知らせる）。
WIN5 の予算と線は、予想のパッケージの formation/buying_defaults.py の既定（ここでは変えない）。WIN5 が失敗しても、ほかのレースの通知は続ける。
最後のレースの通知のあと、発走の 30 分後まで待って結果の速報（0B15）を取り込み、その日の成績を投稿する（結果待ちのレースがあれば 10 分おきに取り直し、
発走の 70 分後には届いた分だけで投稿する）。中央は道具「その日の結果」と同じ表（reports/その日の結果/<開催日>.md を添付）の合計、地方は勝負のレースの買い目の
その日と通算の成績（reports/地方の直前の買い目/results.md を添付）。朝には、予想はあるのに成績を投稿していない前の日（7 日前まで。パソコンを切るなどで
最後のレースまで動かなかった日）を先に投稿する。投稿した日は reports/発走前の通知/成績の投稿/ に残す。成績を出せなくても、レースの通知は続ける。
設定ファイルに ``"auto_buy_project": "<買い目の出たレースを自動で買う見張りの道具のフォルダ>"`` があると、中央の通知は、レースのある日に朝の準備の前に
その見張りを裏で始める（そのフォルダで ``uv run --project <フォルダ> python auto_buy.py --buy --day <開催日>``。始めるプログラムは ``auto_buy_program`` で変えられる。
記録は reports/発走前の通知/logs/自動購入-<開催日>.log）。見張りは通知の記録（reports/発走前の通知/通知の記録/中央/<開催日>/）に買い目の出たレースを見つけるたびに買う。
買う金額の上限・締め切り・二重に買わない決まりは見張りの道具の側にあり、このリポジトリには入っていない。設定が無い・地方（--local）・--dry-run・--no-auto-buy・
1レースだけ（--rid）・WIN5 だけ（--win5）のときは始めない。始められなくても、レースの通知は続ける。
中央の通知は、発走の 30 分前と 20 分前の全券種のオッズも残す（速報の提供は1週間で、あとから取り直せないため）。通知の流れとは別の糸で取り、元DB には入れずに、
元の記録のまま reports/中央のオッズの記録/<開催日>/0B30-<rid>-30分前.rtd に置く（取った回の一覧は同じフォルダの takes.csv、出力は reports/発走前の通知/logs/オッズの記録-<開催日>.log）。
予想・印・買い目には使わない。通知の取り込みと重なる時刻には取らず、取れなくてもレースの通知は続ける。地方（--local）・--dry-run・--no-odds-watch・--rid・--win5 のときは残さない。
ダブルクリックなら同じフォルダの run.bat。毎日自動で動かすなら register_task.bat（中央は 8:30、地方は 8:35 の2つのタスク。解除は unregister_task.bat）。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0])]

from 発走前の通知.auto_buy_watcher import AutoBuyWatcher  # noqa: E402
from 発走前の通知.console_poster import ConsolePoster  # noqa: E402
from 発走前の通知.day_notifier import DayNotifier, Poster, Schedule, Win5  # noqa: E402
from 発走前の通知.day_thread_poster import DayThreadPoster  # noqa: E402
from 発走前の通知.day_thread_store import DayThreadStore  # noqa: E402
from 発走前の通知.discord_bot import DiscordBot  # noqa: E402
from 発走前の通知.discord_webhook import DiscordWebhook  # noqa: E402
from 発走前の通知.notifier_parts import NotifierParts  # noqa: E402
from 発走前の通知.notify_settings import NotifySettings  # noqa: E402
from 発走前の通知.folders import CENTRAL_LOG_NAME, LOCAL_LOG_NAME, LOG_FOLDER, POSTED_RESULTS_FOLDER, PROGRESS_LOG_NAME, THREAD_FOLDER  # noqa: E402
from 発走前の通知.posted_results import PostedResults  # noqa: E402
from 発走前の通知.process_priority import ProcessPriority  # noqa: E402
from 発走前の通知.progress_record import ProgressRecord  # noqa: E402

#: その日のスレッドの名前に付ける種類（中央と地方は別のスレッド）。
CENTRAL_THREAD_KIND, LOCAL_THREAD_KIND = "中央競馬", "地方競馬"
#: --test で投稿する文。
TEST_MESSAGE = "keiba-yosou 発走前の通知: つながりました。開催日は発走の10分前に予想を投稿します。"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", help="開催日 YYYY-MM-DD（既定: 今日）")
    parser.add_argument("--rid", help="このレースだけを今すぐ通知する（16桁の rid）")
    parser.add_argument("--test", action="store_true", help="短い文を投稿して、ウェブフックがつながるかを確かめる")
    parser.add_argument("--dry-run", action="store_true", help="Discord に投稿せず、標準出力に出す")
    parser.add_argument("--no-prepare", action="store_true", help="朝の準備（出馬表・速報の取り込み・全レースの予想）を飛ばす")
    parser.add_argument("--no-sync", action="store_true", help="出馬表の取り込み（jvstore sync）を飛ばす")
    parser.add_argument("--minutes", type=int, help="発走の何分前に取り込みと予想を始めるか（既定: 設定ファイルの値か 10）")
    parser.add_argument("--local", action="store_true", help="地方競馬で動かす（nvdata-store の速報と地方の予想モデル）")
    parser.add_argument("--win5", action="store_true", help="その日の WIN5 だけを今すぐ通知する（中央だけ）")
    parser.add_argument("--no-win5", action="store_true", help="WIN5 を飛ばす（レースの通知だけ）")
    parser.add_argument("--no-results", action="store_true", help="その日の成績の投稿（最後のレースのあとと、朝のさかのぼり）を飛ばす")
    parser.add_argument("--no-auto-buy", action="store_true", help="自動購入の見張り（設定ファイルの auto_buy_project）を始めない")
    parser.add_argument("--no-odds-watch", action="store_true", help="発走の 30 分前・20 分前のオッズを残さない")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = NotifySettings.load()
    poster = _poster(args, settings)
    if args.test:
        poster.post(TEST_MESSAGE)
        print("投稿しました", file=sys.stderr)
        return 0
    day = args.date or (f"{args.rid[:4]}-{args.rid[4:6]}-{args.rid[6:8]}" if args.rid else date.today().isoformat())
    sys.stderr = ProgressRecord(sys.stderr, LOG_FOLDER / f"{PROGRESS_LOG_NAME}{LOCAL_LOG_NAME if args.local else ''}{day}.log")
    print(f"通知を始めます（{' '.join(sys.argv[1:]) or '引数なし'}）", file=sys.stderr)
    if not ProcessPriority().raise_to_normal():
        print("通知の優先度を「通常」に上げられませんでした（通知は続けます）", file=sys.stderr)
    minutes_before = args.minutes or settings.minutes_before
    parts = NotifierParts.local() if args.local else NotifierParts.jra(minutes_before)
    win5 = None if args.no_win5 else parts.win5
    results = None if args.no_results else parts.results
    # 自動購入の見張りは、中央の本番の通知（投稿する・その日を通して動かす）だけが始める
    auto_buy = None if args.local or args.dry_run or args.no_auto_buy else AutoBuyWatcher.from_settings(settings)
    # オッズの記録も同じ（試しの通知を本番の通知と同時に動かしても、同じファイルに書かないように）
    odds_watch = None if args.dry_run or args.no_odds_watch else parts.odds_watch
    posted = PostedResults(POSTED_RESULTS_FOLDER, LOCAL_LOG_NAME if args.local else CENTRAL_LOG_NAME, keep=not args.dry_run)
    notifier = DayNotifier(minutes_before=minutes_before, schedule=parts.schedule, fetcher=parts.fetcher,
                           runner=parts.runner, message=parts.message, poster=poster, store=parts.store, sync=not args.no_sync,
                           win5=win5, win5_minutes=settings.win5_minutes_before, results=results, posted=posted,
                           prepared=parts.prepared, auto_buy=auto_buy, odds_watch=odds_watch)
    if args.win5:
        return _notify_win5(notifier, win5, day)
    if args.rid:
        return _notify_one(notifier, parts.schedule, day, args.rid)
    return notifier.run(day, prepare=not args.no_prepare)


def _poster(args: argparse.Namespace, settings: NotifySettings) -> Poster:
    """投稿先。ボットの合言葉があれば、その日のスレッドの中（``DayThreadPoster``）。無ければ、チャンネルにそのまま。--test はいつもチャンネル。"""
    if args.dry_run:
        return ConsolePoster()
    webhook = DiscordWebhook(settings.require_webhook())
    if args.test or not settings.bot_token or not settings.day_thread:
        return webhook
    kind = LOCAL_THREAD_KIND if args.local else CENTRAL_THREAD_KIND
    return DayThreadPoster(webhook, DiscordBot(settings.bot_token), DayThreadStore(THREAD_FOLDER), kind, members=settings.thread_member_ids)


def _notify_win5(notifier: DayNotifier, win5: Win5 | None, day: str) -> int:
    if win5 is None:
        print("WIN5 は中央の通知だけが扱います（--local・--no-win5 とは一緒に使えません）", file=sys.stderr)
        return 1
    slot = win5.slot(day)
    if slot is None:
        print(f"{day} の WIN5 が元DB にありません（WIN5 の無い日か、速報の WIN5 の取り込みがまだ）", file=sys.stderr)
        return 1
    return 0 if notifier.notify_win5(slot) else 1


def _notify_one(notifier: DayNotifier, schedule: Schedule, day: str, rid: str) -> int:
    race = next((race for race in schedule.read(day) if race.rid == rid), None)
    if race is None:
        print(f"{rid} は {day} のレース一覧にありません（障害レースか、rid の間違い）", file=sys.stderr)
        return 1
    return 0 if notifier.notify(race) else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
