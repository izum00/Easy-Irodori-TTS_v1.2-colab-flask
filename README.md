# Easy-Irodori-TTS v1.2 (Google Colab版 / Flask UI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/izum00/Easy-Irodori-TTS_v1.2-colab/blob/main/Easy_Irodori_TTS_v1.2_Colab.ipynb)

Easy-Irodori-TTS v1.2（制作：ゆうぷろ）を Google Colab の GPU で動かすための版です。
画面を Gradio から **Flask + HTML** に移行しました。保存先にGoogleドライブを指定可能です。

## 使い方
1. `Easy_Irodori_TTS_v1.2_Colab.ipynb` を Colab で開く
2. 「ランタイム → ランタイムのタイプを変更」で **GPU** を選ぶ
3. ① セットアップ（`SOURCE` で「zipをアップロード」を選び、このzipを渡す）→（任意）② Googleドライブ → ③ 起動
4. ③に表示される `https://〜.trycloudflare.com/?key=…` を開く

## このバージョンの変更点
### 生成のたびの待ち時間を削減
Gradio版は、モデルが読み込み済みでも生成のたびに次の処理をしていました。

| 原因 | 対処 |
| --- | --- |
| 毎回 `snapshot_download` で Hugging Face に問い合わせ（ログの「Fetching 3 files」） | 解決済みの場所を記憶し、ダウンロード済みなら通信しない |
| 生成の前後で GPU/RAM の解放処理を2回実行 | 生成前は行わず、結果表示のあとに裏で1回だけ |
| 結果を返す前に Drive 等へ全候補を書き出し | 生成と並行して裏で保存（結果の表示は待たない） |
| 音声ファイルを Gradio のキャッシュへコピーし、「情報取得 → 本体取得」を1つずつ実行 | Flaskから直接配信（Range・長期キャッシュ対応）。全候補を並列に先読み |
| cuDNN が入力長ごとに実行計画を作る（本家の `IRODORI_SDPA_CUDNN`） | 既定で `0`（本家最新版のスイッチ） |
| 候補が全部できるまで1つも聞けない | 候補を1つずつ生成し、できた順に表示（設定でまとめて生成にも切替可） |

画面下の「実行記録」に、待ち・モデル準備・最初の音声まで・合計の秒数を表示します。

### 画面
- 生成した候補を **一覧で並べて** 表示（各行にプレイヤー・シード・長さ・WAV保存）。履歴から切り替えてすぐ再生できます。
- **ZIPで一括ダウンロード**（全部／選択のみ）。`生成情報.txt`（文章・シード等）も入ります。
- 読み辞書：登録・編集・削除、文章入力中に **反映結果をリアルタイム表示**（置き換え箇所を強調）。
- 絵文字パレット（カテゴリ別）。カーソル位置に挿入します。
- 設定は Gradio 版と同じ項目・同じ設定ファイル（`config/settings.json` ほか）を使うので、そのまま引き継げます。
- 生成中の進捗バー、中止ボタン、順番待ち（複数タブ・複数リクエスト対応）。
- アクセスキー付きのリンクのみ開けます（`?key=…`）。

### 本家 Irodori-TTS の更新を取り込み
- 本家を `f01c08c`（2026-11-18）に更新（`IRODORI_SDPA_CUDNN`、ステップ進捗、長さチェック など）。
- モデル追加：**v4-Large**（L4/A100向け・Gemma利用規約）、**Large 量子化 int8**、任意のHFリポジトリ／ファイル指定。
- 「長さチェック」（実験的）に対応。
- T4向けの実験的な `fp16`（計算精度の選択肢）。音が崩れる場合は fp32 に戻してください。
- WAVの形式（24bit標準 / 16bit / 32bit float）を選べます。
- 既定のファイル名を `連番_日付` に変更（以前は空の話者名のため `__` が入っていました）。

> 注意：開発環境にGPUがないため、実機（GPU）での生成は未確認です。サーバー・画面・ZIP・辞書・設定は擬似エンジンで通し確認しています（`python tests/smoke_test.py`）。

## ライセンス・注意事項
配布元：https://booth.pm/ja/items/8942215
音声エンジン・ベース・MF・Large：Aratako / Irodori-TTS、Anime：phasefield-audio。
本人の同意なしの声の複製公開、なりすまし、人をだます目的での利用は禁止です。生成物は利用者の責任で使用してください。

・MITライセンス
https://licenses.opensource.jp/MIT/MIT.html

・Gemma利用規約、禁止用途ポリシー（Largeモデル）
https://ai.google.dev/gemma/prohibited_use_policy
https://ai.google.dev/gemma/terms

# 禁止事項・免責事項
・本人の同意なしに声を複製して公開したり、なりすまし等の悪用はしないでください。

・人をだます目的での使用や誤情報の拡散等に使用するのも厳禁です。

・参照音声を使わない場合であっても、偶然実在の人物に似た音声となる可能性があります。

・生成物の利用は、利用者の責任で適用される法令・規則に従ってください。

・ユーザーは生成音声の使用に関するリスクと責任を負うものとします。

・本アプリは「現状のまま」提供され、開発者は一切の責任を負いません
