# 蚕CHANNEL 開発引き継ぎ

2026年12月5日時点。新しいチャットでは [再開用プロンプト](NEXT_CHAT_PROMPT.md) を使う。

## 目的と運用

OBSの撮影映像や検証画像から、1〜5齢の蚕を個体ごとに検出し、見える頭数と体長・体幅を推定する。単位はpxと、基準線を設定した場合のcm。見切れ・重なりのある個体は全長を保留し、測れる可視部分を別に記録する。OBSの温湿度パネルへの直接反映は後回し。

Windowsで無料・ローカル動作。通常の入口は `蚕チェック.bat` 1本。自宅は `parsonal`（この綴りが正規）、学校は `school`。学校用は `X:\python 3.12\python.exe` を使う。アプリ・ランタイム・記録はBATのあるフォルダ内に置き、AppDataに新規保存しない。通常配布は既存の署名付き更新を使う。

## 配布と開発の状態

| 項目 | 状態 | 保存場所 |
| --- | --- | --- |
| BATが取得する公開版 | 両方とも `2026.11.12-v13`、配布番号 **24** | [自宅用フィード](https://github.com/sasakinoriyuki/kaiko_size_check/blob/parsonal/.updates/channel.json) / [学校用フィード](https://github.com/sasakinoriyuki/kaiko_size_check/blob/school/.updates/channel.json) |
| v13変更 | 改善モードの連続修正、完了済みZIP取り込み、動画・撮影日を分けた学習準備、背景除外の試験学習。候補モデルは別に保存 | [改善モード](IMPROVEMENT_MODE.md) |
| 個体単位の候補モデル評価 | 通常の検出器で確認済み輪郭と一対一照合。見逃し・余分な頭数・輪郭・部分個体への全長推定を報告 | [評価のコミット](https://github.com/sasakinoriyuki/kaiko_size_check/commit/118353b78bdf422e6ac4000aacee8898689c7358) |
| v14候補 | 細かく探索で、すでに他の蚕を数えていても弱い候補を拡大再確認。実画像での精度確認と署名・公開が未完了 | [検出変更](https://github.com/sasakinoriyuki/kaiko_size_check/commit/6f378c04e20b8b79412bd01e4aa6048d96b4be5e) |
| v14の未署名ZIP | 両プロファイルをWindowsで起動し、合成画像で動作を確認。成果物は2026年12月28日22:52ごろまで（日本時間） | [検証・ZIP](https://github.com/sasakinoriyuki/kaiko_size_check/actions/runs/46151674103) |
| Windows診断 | 現行v13で通常と細かく探索を実行し、検出直後・絞り込み後・最終候補の座標をJSONに記録 | [診断BAT](https://github.com/sasakinoriyuki/kaiko_size_check/blob/b23008bcf5dbad7f1ff42f48d0846e233ed9de6b/tools/kaiko_detection_trace.bat) / [Pythonソース](https://github.com/sasakinoriyuki/kaiko_size_check/blob/b23008bcf5dbad7f1ff42f48d0846e233ed9de6b/tools/detection_trace.py) / [Windows検証](https://github.com/sasakinoriyuki/kaiko_size_check/actions/runs/47097706516) |

v13の公開パッケージは両ブランチの `.updates/` にあり、元ファイルを取得できる。v14候補の再生成には [ステージング処理の固定リビジョン](https://github.com/sasakinoriyuki/kaiko_size_check/blob/b23008bcf5dbad7f1ff42f48d0846e233ed9de6b/automation/stage_fine_search_release.py) を使う。これは公開中の署名済みv13を検証して展開し、検出コードとマニフェストを差し替える。既存の学校・自宅向けフィードがv13であることが前提。将来フィードが進んだら、既存パッケージを上書きせず、下の固定コミットのフィードと保存済みv13アーカイブを使って再構築する。

- 自宅用のv13配布を含む固定コミット `1d1133b5955ede17122fbe4700f814208b8c1f48`。パッケージは `.updates/package_24_5293cea0c9cc.b64`。
- 学校用のv13配布を含む固定コミット `767c8da623b1f1e7a73a6baadbb4f6754bd0cc0c`。パッケージは `.updates/package_24_427541aa291f.b64`。
- v14候補の配布番号は25。自宅用ZIPのSHA256は `bd7bff61d780c52c1b152efbb80ee534248c2fc266de83108d779962f7b4dc98`、学校用は `1229a2b2e805448952beef1394bed3190a8eeebcc533fa4b6c9f878f854986a0`。

## 最優先で再開する作業

1. 受け取り済みの `detection_trace.json` を、新しいチャットに添付して読み込む。添付を開けない場合はJSONのテキストを貼る。診断BATは実行済み。
2. 対象は茶色い餌と硬貨のある2齢8日目の場面（配信内表示2026年11月9日22:39:50）。元の検証ZIPは `sample_20261109_224045_c2d6c5b1.zip`。スクリーンショットではv13が3頭、要確認9候補、全長0頭分を表示。「要確認の候補も表示」をオンにしても、左端の縦長の白い個体に沿う灰色の輪郭は確認できなかった。映像に写り込んだ別の頭数表示の「4頭」は全画像の正解として扱わない。
3. JSONは `runs.standard` と `runs.fine` に `before_filters`、`after_filters`、`final` がある。 `box` は元画像の `[x1,y1,x2,y2]`。元画像と `source_size` を使って対象の座標を特定し、両モードの候補を照合する。検出直後はモデルから返った候補であり、信頼度・NMS処理より前の生出力ではない。絞り込み後はタイル境界・彩度・自作背景除外を通り、輪郭統合前の候補。初回の候補に無ければ拡大条件や検出器を調べ、途中で消えればどの条件で落ちたかを切り分ける。候補の矩形だけで同一個体と断定せず、可能なら重ね描画で確認する。
4. v14候補は絞り込みを通過した弱い候補を追加確認するため、今回の個体に効くかは未確認。同じZIPでv13と比較し、拾った個体・誤検出・全長保留を確認する。実画像の改善とWindowsの回帰テストを確認してから、署名できる環境で [既存の配布手順](PUBLISHING.md) に沿って更新する。

## GitHubの外で引き継ぐデータ

このリポジトリは公開。利用者が送ったJSON、元画像・録画、検証ZIP、修正ラベル、測定CSVは公開履歴に入れず、新しいチャットへ必要なものだけ添付する。通常は先に `detection_trace.json`、画像の重ね合わせが必要なときに上記2齢の元ZIP。全体の学習を再開する場合は過去の修正ZIPや実画像も必要になる。アプリの `data` をPCで保持していれば、元画像を取得し直さずに使える。

旧クラウドの `/workspace` は接続タイムアウトで読めていない。以前の作業記録では `/workspace/work/review100_20261110` に100枚の元画像・候補キャッシュ、`/workspace/work/review_learning_20261112` にv13の検証ログ・配布記録があった。これらのファイルが新規チャットに移ったか、旧環境から回収できるかは未確認。GitHubには公開済みのコードと配布物、テストの履歴がある。

既存の配布署名鍵が必要な作業は、所有者が管理する安全な署名環境で行う。秘密鍵をGitHub、チャット、Actions成果物へ入れない。新しいクラウド環境で旧環境の鍵が自動的に見つかるとは想定しない。署名手段がなければ候補の作成・検証まで進め、配布フィードは変更しない。
