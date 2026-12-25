# 174_GrokkingTaskForm — グロッキングは「課題」ではなく「答え方」で決まる

Claude(Fable 5.2)と一緒に 2026-12-25〜26 に行った小実験の記録です。
数値はすべて `expected_output.txt` にあり、`python3 sym.py ...` / `python3 plantmod.py ...` で再現できます(numpy のみ、1 本 1〜4 分、CPU)。

## 問い

グロッキング(訓練を覚え切ったずっと後で、突然テストが解けるようになる現象)が
**どの課題で起きて、どの課題で起きないのか**は未解決とされている(Bertolotti & Cazzola 2026 の総説など)。

前回(152_DigitCrossover の続き)で、同じ入力・同じネットなのに
- 「2 数で違う部品(フェルミ・ディラック素数)は**どれか**」(64 分類)は 1200 ステップで 100%
- 「違う部品は**いくつか**」(7 分類)は 6 万ステップでも 67%

という対比が出た。なぜか。

## 設計

6 個の部品の有無で決まる 64 個の数 → 全 4096 組、半分を訓練に使う。
ネットは 1 隠れ層 ReLU MLP(幅 256)、AdamW(lr 1e-3、重み減衰 1.0)、全バッチ。前回と同一。

| 実験 | 目的 |
|---|---|
| A. 集まり / 個数 を半分のデータと全データで学習 | 自然に見つかる解の重みの大きさ(ノルム)を比較 |
| B. 個数の正解の仕組みを手で重みに植え付けて学習 | 規則解が重み減衰のもとで生き残るか |
| C. 個数の答え方を変える:数値出力(回帰)、累積 6 ビット(d ≥ k) | 出力形式が決めるのか |
| D. 剰余の足し算 (p = 59) にフーリエ規則を植え付け | 試験 B の妥当性確認(起きる課題では生き残るはず) |

## 結果

| 課題 / 出力形式 | 未知の正答率 | ノルム | 部品ごとの波の割合 |
|---|---|---|---|
| 集まり(64 分類) | 1.000 | 78 | (単一波集中 0.99) |
| 個数(7 分類)seed 0 / 1 | 0.655 / 0.682 | 69 / 69 | 0.17 / 0.18 |
| 個数(7 分類)全データで学習 | — | 70 / 70 | 0.23 / 0.27 |
| **個数(7 分類)に正解を植え付け**(2 つの強さ) | 1.000 → **0.688 / 0.687** | 220 / 110 → **69 / 69** | 1.00 → 0.14 / 0.15 |
| 個数(数値出力) | 0.915 / 0.891 | 28 / 28 | 0.80 / 0.79 |
| 個数(累積 6 ビット) | **0.974 / 0.974** | 89 / 88 | 0.63 / 0.65 |
| 剰余の足し算に規則を植え付け(3 本) | 1.000 → **1.000 / 0.999 / 1.000** | 250 / 174 / 250 → **98 / 98 / 98** | フーリエ 1.00 → 0.84〜0.86 |

距離別(d = 0..6)の未知正答率:
- 7 分類: [0.00, 0.26, 0.74, 0.84, 0.73, 0.28, 0.00]
- 数値出力: [0.66, 0.73, 0.96, 1.00, 0.99, 0.69, 0.16]
- 累積 6 ビット: [0.18, 1.00, 1.00, 1.00, 1.00, 1.00, 0.26] — 端(各 64 組、訓練に半分)以外は全問正解

## 解釈

1. **個数の 7 分類では、規則解のほうが暗記解より重みが大きい。**
   植えた正解(ノルム 110〜220)は、重み減衰のもとで学習を続けると捨てられ、
   無作為初期化から到達するのと同じ「ノルム 69・正答率 69%」の解に落ちる。
   重み減衰は規則へ向かう力ではなく、規則から遠ざける力として働く。
   これは「暗記解と規則解のノルム差が遅延を決める」理論(Truong et al. 2026)の
   「差が負なら起きない」側の実例になっている。
2. **同じ問いでも答え方を変えると解ける。** 数値出力(ノルム 28)、累積 6 ビット(97%)では
   ネットは部品ごとの構造を自力で見つける。
   7 分類では「d = 3 のときだけ高い」という山形の応答を 7 個作る必要があり、
   ReLU では折れ線を重ねて作るため重みが大きくなる。数値や累積(閾値)なら d を線形に出すだけで済む。
3. **植え付け試験は、起きる課題では規則を保つ。** 剰余の足し算に植えたフーリエ規則は、
   ノルムが 250 → 98(自然にグロッキングした解の 95 とほぼ同じ)まで縮んでも
   テスト 100% を保った。ネットは規則を捨てずに、より安い書き方に作り直している。
   個数の 7 分類との対比がこの実験の中心。
4. 入力側の対称性(部品の置換・反転)は集まりと個数で同一。決めたのは対称性ではなく出力の書き方。

一行で: **グロッキングが起きるかは「課題 × 出力形式 × ネットの部品」で、正解の仕組みが暗記より小さい重みで書けるかどうかで決まる。**
「正解を植えて重み減衰のもとで生き残るか」は、規則の形が分かっている課題なら使える判定法。

## 限界

- 植えた仕組みは手作りで、もっと安い書き方が存在する可能性は残る(学習自身は 2 万ステップ・2 seed で見つけなかった)。
- 各条件 1〜3 回。数値は目安。
- 1 隠れ層 ReLU MLP のみ。Transformer や別の活性化関数では未確認。

## 再現

```
python3 sym.py count 0.5 1.0 20000 0        # 7 分類
python3 sym.py count 0.5 1.0 20000 0 4.0    # 正解を植え付け(強さ 4)
python3 sym.py reg   0.5 1.0 20000 0        # 数値出力
python3 sym.py ord   0.5 1.0 20000 0        # 累積 6 ビット
python3 sym.py xor   0.5 1.0 20000 0        # 集まり
python3 plantmod.py 59 0.5 1.0 10000 0 16 4 # 剰余の足し算に規則を植え付け
```
引数: task frac wd steps seed [plant_scale] / p frac wd steps seed scale nfreq。ログは JSON で出力。

## English summary

Same inputs (pairs of 64 numbers built from 6 Fermi–Dirac prime "genes"), same 1-hidden-layer ReLU MLP, AdamW with weight decay 1.0, 50% of pairs for training.
"Which genes differ" (64-way) groks at step 1200; "how many genes differ" as a 7-way classification never does (66–68%).
Planting a hand-built correct circuit for the count task (test 100% at step 0, norm 110–220) and continuing training under weight decay destroys it: the net converges to the same non-generalizing norm-69 solution reached from random init.
Re-encoding the same target as a scalar (regression, norm 28, 89–92%) or as 6 cumulative thresholds d ≥ k (97%, interior distances 100%) makes the structure learnable.
As a control, planting a Fourier circuit for (a+b) mod 59 keeps 100% test accuracy while the norm shrinks 250 → 98 (the naturally grokked solution has norm 95).
Reading: grokking requires the rule to be cheaper (in weight norm) than memorization; for the 7-way count head it is not, so weight decay pushes away from the rule. Whether grokking occurs depends on task × output encoding × architecture, not on the task alone. "Plant the rule and see if it survives weight decay" is a usable test when the rule is known.
