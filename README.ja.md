# Blend Translate

[English](README.md) | 日本語

語学学習者向けのブラウザ拡張機能です。ウェブページの原文と翻訳を組み合わせ、学習中の言語を必要なだけサポートを受けながら読むことができます。

翻訳はすべてお使いのデバイス上で行われます。拡張機能はWebGPUを通じてGPU上で[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF)モデルを実行するため、ページテキストがサーバーに送信されることはありません。

ChromeとFirefoxで動作します。

## ミキシングレベル

テキストの翻訳範囲を、いくつかのフレーズからすべてまで自由に選択できます。例えば、英語をターゲット言語とした日本語のページ（**太字**＝翻訳済み）を読む場合：

| レベル | 見えているもの | 例 |
|---|---|---|
| 1 | 最も難しい25%のフレーズを翻訳した原文 | 5段階の翻訳レベルを切り替えられる、**on-device translation**のブラウザ拡張機能。 |
| 2 | フレーズの半分を翻訳した原文 | 5段階の**translation levels**を切り替えられる、**on-device translation**の**browser extension**。 |
| 3 | 原文のフレーズを半分残した翻訳 | **A** ブラウザ拡張機能 **for** オンデバイス翻訳 **that lets you switch between five** 翻訳レベル**.** |
| 4 | フレーズの25%を元の言語のまま翻訳したもの | **A browser extension for** オンデバイス翻訳 **that lets you switch between five translation levels.** |
| 5 | 全訳 | **A browser extension for on-device translation that lets you switch between five translation levels.** |

低いレベルではページの言語がより多く表示され、高いレベルではターゲット言語がより多く表示されます。ターゲット言語を学習している場合は、低いレベルから始めて、上達に合わせてレベルを上げてください。ページの言語を学習している場合は、高いレベルから始めて、レベルを下げてください。

## 特徴

- **プライベート。** サーバーなし、翻訳APIなし、アカウントなし、アナリティクスなし。ネットワークリクエストは、Hugging Faceからの単発のモデルダウンロードのみです。[PRIVACY.md](PRIVACY.md)を参照してください。
- **ホバーで原文を表示。** ハイライトされたフレーズにカーソルを合わせると、元のページでどのように記述されていたかを確認できます。
- **ページの動作を維持します。** 翻訳後もリンクはクリック可能なままです。翻訳されるのは本文のみで、メニューやボタン、ファイル名、その他のインターフェーステキストはそのまま保持されます。
- **表示内容を翻訳します。** 段落は、後からページに追加された内容も含め、スクロールして表示される際に翻訳されます。
- **翻訳ウィンドウ。** 翻訳サイトのように、入力・貼り付けたテキストを入力しながら 5 段階のレベルで翻訳します。ポップアップのボタンか Alt+Shift+T で開きます。ほかの場所をクリックすると閉じ、テキストは次に開いたときに残っています。
- **対象言語：** 日本語、やさしい日本語、英語、簡体字中国語、韓国語、フランス語、ドイツ語、スペイン語。ソース言語はページから検出されます。

## Web 版

翻訳ウィンドウは、拡張機能なしの Web ページとしても使えます: [u-haru.github.io/Blend-Translate](https://u-haru.github.io/Blend-Translate/)。仕組みは同じで、モデルはブラウザ内で動き、入力した文章はどこにも送信されません。モデル（573MB）はダウンロードボタンを押したときにだけダウンロードされ、その後はそのサイト用のブラウザのストレージに保存されます。

## 要件

- Chrome、またはFirefox 142以降。
- WebGPU。この拡張機能はモデルをCPU上で実行しないため、WebGPUがないとブラウザでは動作しません。
- モデル用に約600MBの空きディスク容量。

## インストール

この拡張機能はまだChromeウェブストアやFirefoxアドオンには追加されていません。手動でインストールしてください：

1. [リリース](https://github.com/u-haru/Blend-Translate/releases)から `blend-translate-chrome-<version>.zip` または `blend-translate-firefox-<version>.zip` をダウンロードして解凍するか、[ソースからビルド](#ソースからビルドする)してください。
2. ブラウザに読み込んでください：
   - **Chrome:** `chrome://extensions` を開き、**開発者モード**を有効にして **展開済みの読み込み** をクリックし、解凍済みのフォルダを選択します。
   - **Firefox:** `about:debugging#/runtime/this-firefox` を開き、**Load Temporary Add-on…** をクリックして、解凍したフォルダ内の `manifest.json` を選択します。Firefox は終了時に一時的なアドオンを削除します。恒久的なインストールには、Mozilla が署名したアドオンが必要です。

## 使い方

1. ツールバーの Blend Translate アイコンをクリックして、ポップアップを開いてください。
2. 翻訳をオンにして、レベルとターゲット言語を選択してください。変更は直ちに現在のページに反映されます。
3. 翻訳を最初にオンにすると、拡張機能がモデル（約570 MB）をダウンロードしてブラウザのストレージに保存します。その後はストレージから読み込まれるため、Chromeでは数秒、Firefoxでは約13秒かかります。

ポップアップには、モデルのステータス（ダウンロード中、読み込み中、準備完了）と現在のページの翻訳進捗が表示されます。ページ右下の小さなインジケーターには、ページの翻訳中の進捗が表示されます。

元のページを復元するには、翻訳をオフにしてください。

## 制限事項

- レベル3～5では、リンクなどの整形テキストは元の要素のコピーから再構築されます。リンクとその属性は保持されますが、その中のアイコンや画像、およびそれらに付随するスクリプトは保持されません。翻訳をオフにすると、元の要素が復元されます。
- 表示されていないタブは、切り替えると翻訳されます。
- FirefoxはChromeよりも動作が遅い。GPUから各結果を返すのに少なくとも約100msかかるため、ページの翻訳には数倍の時間がかかる。例えば、RTX 5090搭載のPCでは、Wikipedia記事の可視部分をレベル3で翻訳するのに、Firefoxでは約1.6秒、Chromeでは0.3秒かかる。

## ソースからビルドする

[Bun](https://bun.sh/)が必要です。

```sh
bun install
bun run build    # outputs dist/chrome, dist/firefox and dist/pages (the web version)
```

Chrome と Firefox のビルドには同一のコードが含まれています。各ビルドには、ブラウザが使用するマニフェストキーとファイルのみが含まれています。[インストール](#インストール)の手順に従って、出力フォルダを読み込みます。

自動ブラウザではポップアップを開けません。自動テストの場合、`OUTDIR=dist-test PLAMO_TEST_LEVEL=3 bun build.ts` とすることで、レベル3で既に翻訳が有効なテストビルドを作成できます。

### テスト

```sh
bunx tsc --noEmit                    # type check
bun engine/test/prompt.test.ts       # prompt escaping; needs nothing else
```

その他のテストでは、エンジンをネイティブの llama.cpp と照合し、`.native/` 内のモデルファイルを必要とします。トークナイザーとCPUリファレンスはBunで実行し、GPUカーネルとフルエンジンはChromeで実行します。実行方法については [engine/SPEC.md](engine/SPEC.md#tests) を参照してください。

### 仕組み

拡張機能では llama.cpp や WebAssembly は使用していません。TypeScript と WGSL のコンピュートシェーダーで書かれた独自の推論エンジンを [`engine/`](engine/) に搭載しています。リファレンスプロンプトでは、ネイティブの llama.cpp とまったく同じトークンを生成します。RTX 5090 搭載の PC で Chrome では、1 回の翻訳につき 1 秒あたり約 450 トークン、6 回の翻訳を一度に行うことで合計 1,000 トークンほど生成します。

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): コンテンツスクリプト、モデルホスト、およびエンジンの連携方法。
- [engine/SPEC.md](engine/SPEC.md): モデルの計算ロジックと、エンジンが準拠するGPUの規約。

## ライセンス

- 翻訳モデル PLaMo 3 Translate 0.8B は [PLaMo Community License](licenses/PLaMo-Community-License-ja.txt) のもとで配布されています。拡張機能には同梱されておらず、初回利用時に Hugging Face からダウンロードします。 **Built with PLaMo.**
- このエンジンには、[llama.cpp](https://github.com/ggml-org/llama.cpp)（MITライセンス）から移植されたコードが含まれています。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。これらの通知は拡張パッケージにも含まれています。
