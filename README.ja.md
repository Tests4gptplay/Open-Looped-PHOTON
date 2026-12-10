# Open Looped-PHOTON

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

PHOTON の階層型言語モデルに反復計算を組み込み、内部ループの状態と再帰生成で更新する文脈の状態を分けて扱う、独立した研究プロトタイプです。

## アーキテクチャ

トークンを下位層から二段階で文脈表現に符号化し、上位層から順に復号します。観測済みの接頭辞は変えず、復元誤差を使って内部状態を反復更新します。**RecGen が最上位の KV キャッシュに新しい項目を追加するのは、メタコンテキストが一つ確定したときだけです。** 内部ループで試算した状態は、確定済みのキャッシュに書き込みません。

[PHOTON 論文](https://aclanthology.org/2026.acl-long.1778/)に基づく独立実装です。[OpenPHOTON](https://github.com/nj-1015/OpenPHOTON) は別の研究プロジェクトで、本リポジトリのコードのベースではありません。

## 現時点で確認できていること

- 12,373 パラメータの文字単位モデルを学習・保存し、重みを読み戻して、学習時と同じストリーミング処理で生成できます。
- 入力を固定し、フィードバックを厳密に過去の位置から受け取る条件下では、減衰付きの内部更新に一意の不動点があります。この結論は内部更新に限られ、自由生成の軌跡全体には適用しません。
- 各下位チャンクの先頭に、直前の観測済み文字を渡す変更（B）を、同じ条件で学習した元のモデル（A）と比較しました。パブリックドメインの2冊で、3つの乱数シードすべてについて、評価用文章の交差エントロピーが低下しました。数値は1文字あたりの nats で、小さいほど良好です。

| Corpus / コーパス / 语料 | A (v0.7) | B (v0.8) | Bigram |
| --- | ---: | ---: | ---: |
| Alice | 2.8053 | 2.5761 | 2.4276 |
| Oz | 2.6594 | 2.4547 | 2.3144 |

交差エントロピーではまだ bigram ベースラインを下回る性能で、生成文も断片的です。CPU 上で検証できるアーキテクチャですが、実用的な言語能力、OpenPHOTON に対する優位性、Qwen の重みとの互換性は確認していません。

## チェックポイントを実行する

Linux、Python 3.12、CPU 版 PyTorch 2.10：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python experiments/generate.py checkpoints/v08-oz-B-7407.pt "once more the" --characters 48
```

貪欲法で生成する場合は `--greedy` を指定します。[チェックポイント](checkpoints/)には、2冊それぞれの A/B 両条件について、事前に決めた最初のシードの重みを収録しています。データのハッシュ、再現手順、検証の範囲は [研究メモ](docs/RESEARCH.md) を参照してください。

## 次に検証すること

RecGen が状態を繰り返し確定する際に、どの程度の情報が残るかを測ります。その後、初期値・データ・パラメータ数・計算量をそろえ、同じ階層構造で内部ループの有無を比較します。

## プロジェクトへの支援

[GitHub Sponsors](https://github.com/sponsors/Tests4gptplay) · [Ko-fi](https://ko-fi.com/kou392350) · [Alipay（支付宝）](SPONSOR.md)
