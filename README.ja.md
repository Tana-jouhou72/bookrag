[English](README.md) | **日本語**

# BookRAG 📚

技術書の章（PDF）について質問すると、**参照元のPDF名とページ番号付き**で回答を返すRAGアプリです。すべてローカル環境で動作します。

『Hands-On Machine Learning with Scikit-Learn and PyTorch』（Aurélien Géron著）の復習のために作りました。忘れた概念があったとき、PDFを手作業で探す代わりにBookRAGに質問できます。

![デモ](docs/demo.png)

## 仕組み

```
PDF ──► ページごとのテキスト ──► チャンク ──► 埋め込み ──► ChromaDB
                                                              │
質問 ──► 質問の埋め込み ──► 上位k件を検索 ◄──────────────────┘
                                  │
                      検索したチャンク + 質問
                                  │
                         Qwen 3.5 9B（Ollama）
                                  │
                   回答 + [ch9.pdf p.17] 形式の出典
```

1. **読み込み** – PyMuPDFでPDFからページごとにテキストを抽出します。
2. **チャンク分割** – 各ページを500文字ずつ（100文字の重なりあり）に分割し、ページ番号を保持します。
3. **埋め込み** – `all-MiniLM-L6-v2` で各チャンクを384次元のベクトルに変換します。
4. **保存** – ベクトル、テキスト、メタデータ（PDF名・ページ番号）を永続化したChromaDBのコレクションに保存します（コサイン距離）。
5. **検索** – 質問をベクトルに変換し、類似度が最も高い6件のチャンクを取得します（特定のPDFに絞り込むことも可能）。
6. **生成** – ローカルのLLMが検索したチャンクのみを根拠に回答し、各内容の出典ページを示します。

## 使用技術

| 項目 | ツール |
|---|---|
| PDFテキスト抽出 | PyMuPDF |
| 埋め込み | Sentence Transformers（`all-MiniLM-L6-v2`） |
| ベクトルデータベース | ChromaDB |
| LLM | Qwen 3.5 9B（Ollamaでローカル実行） |
| 言語 | Python |

## 評価

第9章について、回答が載っているページを正解として付けた質問を20問作成し、検索で正しいページを取得できる割合を測定しました（全PDFを対象に検索）。

| 指標 | スコア |
|---|---|
| Hit@1 | 85%（17/20） |
| Hit@3 | 100%（20/20） |
| Hit@6 | 100%（20/20） |
| MRR | 0.917 |

*設定：all-MiniLM-L6-v2、チャンクサイズ500 / 重なり100、top_k = 6*

1位にならなかった3問も、正解ページは2〜3位に入っていました。これらのケースでは、1位の結果が質問と同じ単語を含んでいるものの、関連する別のトピックについての内容でした（例：パーセプトロンの節で「multiclass」に触れている部分）。これは埋め込み検索によくある弱点です。

## ディレクトリ構成

```
bookrag/
├── src/
│   ├── pdf_loader.py          # PDF → {page, text} のリスト
│   ├── chunking.py            # ページ → 重なりのあるチャンク（JSONで保存）
│   ├── embedding.py           # チャンク → 埋め込み（.npyで保存）
│   ├── ingest.py              # チャンク + 埋め込み → ChromaDB
│   ├── retrieval.py           # 質問 → 上位k件のチャンク
│   ├── generation.py          # チャンク + 質問 → LLMの回答
│   ├── rag.py                 # 対話形式で質問できるループ
│   └── evaluate_retrieval.py  # Hit@k / MRR による評価
├── eval/
│   └── ch9_questions.json     # 正解ページ付きのテスト質問
└── requirements.txt
```

## 実行方法

**必要なもの：** Python 3.11以上、Qwenモデルをダウンロード済みの[Ollama](https://ollama.com)

```bash
git clone https://github.com/Tana-jouhou72/bookrag.git
cd bookrag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:9b
```

PDFを `data/book/` に置き（著作権の関係で、書籍のPDFはこのリポジトリに含めていません）、PDFごとに次の処理を実行します。

```bash
python src/chunking.py    # 入力: ch9.pdf
python src/embedding.py   # 入力: ch9
python src/ingest.py      # 入力: ch9
```

質問する：

```bash
python src/rag.py
```

検索の評価：

```bash
python src/evaluate_retrieval.py
```

## 学んだこと

- RAGパイプライン全体の流れと、**回答の質は検索の質に左右される**ということ。質問にタイプミスがあったり、取得するチャンクが少なすぎたり（top_k = 3）すると、LLMに十分な文脈が渡らず、回答の質が下がりました。
- 埋め込みとコサイン類似度の仕組み、そしてChromaDBが返すのはコサイン*距離*であること（類似度 = 1 − 距離）。
- プロンプトの重要性。「与えられた文脈のみを使う」「答えがない場合はそう伝える」と指示することで、モデルが事実をでっち上げるのを防げます。
- 感覚ではなく数値で判断すること。小さな評価セットを作ったことで、設定の違いを数値で比較できるようになりました。
- feature ブランチとプルリクエストを使ったGitの開発フロー。

## 今後の改善点

- 固定の文字数ではなく、トークン単位や文単位でのチャンク分割
- 検索結果から、同じページのほぼ重複したチャンクを除外する
- 処理済みのPDFはスキップし、内容が変わったPDFだけ再処理する
- PDFのページ番号ではなく、書籍に印刷されたページ番号を表示する
- シンプルなWeb UI（Streamlitなど）
