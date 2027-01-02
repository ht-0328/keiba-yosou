"""道具「発走前の通知」が使う置き場所の定数。"""

from __future__ import annotations

from pathlib import Path

#: keiba-yosou（この道具が入っているリポジトリ）。
PROJECT = Path(__file__).resolve().parents[2]
#: 速報を取り込む jvdata-store（keiba-yosou の隣）。
STORE_PROJECT = PROJECT.parent / "jvdata-store"
#: 元DB のファイル名（jvdata-store の中）。
STORE_DB = "jvdata.duckdb"
#: 設定（ウェブフック URL）と記録を置く場所（Git 対象外）。
DEFAULT_FOLDER = PROJECT / "reports" / "発走前の通知"
#: その日の通知のスレッドの ID を覚える場所（``<開催日>-<中央競馬|地方競馬>.json``）。
THREAD_FOLDER = DEFAULT_FOLDER / "スレッド"
#: 別プロセス（取り込み・予想）の出力を残す場所。
LOG_FOLDER = DEFAULT_FOLDER / "logs"
#: 通知そのものの進み具合（画面に出す行）の記録のファイル名の頭（``進み具合-<開催日>.log``。地方は ``進み具合-地方-<開催日>.log``）。
PROGRESS_LOG_NAME = "進み具合-"
#: 中央の通知に添付する全頭の表の画像を置く場所（``<開催日>/<rid>.png``）。
CENTRAL_FOLDER = DEFAULT_FOLDER / "中央"
#: 中央の通知の記録（通知した型・印・買い目・金額と、その時の版・時刻・投稿できたか。``<開催日>/<通知ID>.json``）を置く場所。
#: その日の結果は、この記録を精算する。
NOTICE_RECORD_FOLDER = DEFAULT_FOLDER / "通知の記録" / "中央"
#: 中央のレースの、発走の 30 分前と 20 分前の全券種のオッズ（元の記録のまま）と、取った回の一覧を置く場所。予想には使わない。
#: 10 分前の分は、通知の取り込みが元DB に残している。
ODDS_SNAPSHOT_FOLDER = PROJECT / "reports" / "中央のオッズの記録"
#: 今週の予想の入口（別プロセスで動かす）。
FORECAST_SCRIPT = PROJECT / "tools" / "今週の予想" / "forecast.py"
#: 地方の速報を取り込む nvdata-store（keiba-yosou の隣）。
LOCAL_STORE_PROJECT = PROJECT.parent / "nvdata-store"
#: 地方の元DB のファイル名（nvdata-store の中）。
LOCAL_STORE_DB = "nvdata.duckdb"
#: 地方の予想の結果（predict の JSON）を置く場所。
LOCAL_FOLDER = DEFAULT_FOLDER / "地方"
#: 地方の予想の入口（予想モデルの predict と荒れ具合の予想を同じ接続で出す。別プロセスで動かす）。
LOCAL_PREDICT_SCRIPT = PROJECT / "tools" / "発走前の通知" / "local_predict.py"
#: 事実表の写し（前の日までの事実表。``<元DB のファイル名の幹>-<開催日>.parquet``）の置き場所。予想のプロセスが ``--facts-cache`` で受け取る
#: （部品 ``共通.facts_cache``。レースごとの予想で事実表を全部作り直さないため）。
FACTS_CACHE_FOLDER = DEFAULT_FOLDER / "事実表の写し"
#: 地方の朝の準備で事実表の写しを作る入口（別プロセスで動かす）。
FACTS_WARM_SCRIPT = PROJECT / "tools" / "発走前の通知" / "warm_facts.py"
#: 地方の記録のファイル名の頭（中央の記録と分ける）。
LOCAL_LOG_NAME = "地方-"
#: WIN5 の予想（予想「近走と適性からWIN5の買い目を決める」の predict。予算と線は予想のパッケージの formation/buying_defaults.py の既定）。
WIN5_PROGRAM: tuple[str, ...] = ("python", "-m", "yosou.form_aptitude_win5_tickets", "predict")
#: WIN5 の予想の記録のファイル名の頭。
WIN5_LOG_NAME = "WIN5-"
#: 裏で動かす WIN5 の予想が読む、元DB の写しの置き場所（``<開催日>/jvdata.duckdb``。予想が終わったら消す）。
WIN5_SNAPSHOT_FOLDER = DEFAULT_FOLDER / "WIN5の元DBの写し"
#: ばんえい（帯広）の予想の結果（道具「ばんえいの予想」の predict の JSON）を置く場所。
BANEI_FOLDER = DEFAULT_FOLDER / "ばんえい"
#: ばんえいの予想の入口（別プロセスで動かす）。
BANEI_PREDICT_SCRIPT = PROJECT / "tools" / "ばんえいの予想" / "predict.py"
#: ばんえいの記録のファイル名の頭。
BANEI_LOG_NAME = "ばんえい-"
#: その日の成績を投稿したかの記録（``<中央-|地方-><開催日>.md``。中身は投稿した文）を置く場所。
POSTED_RESULTS_FOLDER = DEFAULT_FOLDER / "成績の投稿"
#: 中央の成績の記録のファイル名の頭（地方は ``LOCAL_LOG_NAME``）。
CENTRAL_LOG_NAME = "中央-"
#: 地方の4対象（ばんえい・交流重賞・高知ファイナル・南関東）の、決めた方式の判断と通知の文（``<開催日>/<rid>.json``）を置く場所。
LOCAL4_FOLDER = DEFAULT_FOLDER / "地方4対象"
#: 4対象の予想の部品（研究「地方の4対象の予想」の本番の入口。どれも別プロセスで動かす）。発走前の1レースの判断・朝の準備・その日の成績。
LOCAL4_LIVE_FOLDER = PROJECT / "research" / "地方の4対象の予想" / "analysis" / "live"
LOCAL4_DECIDE_SCRIPT = LOCAL4_LIVE_FOLDER / "decide.py"
LOCAL4_PREPARE_SCRIPT = LOCAL4_LIVE_FOLDER / "prepare.py"
LOCAL4_RESULTS_SCRIPT = LOCAL4_LIVE_FOLDER / "results.py"
#: 4対象の記録のファイル名の頭。
LOCAL4_LOG_NAME = "地方4対象-"
