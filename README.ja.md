# Focus Stack Studio

[繁體中文](README.md) · [English](README.en.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

Python と HTML で作ったフォーカススタッキング（深度合成）のプロトタイプです。現在の構成は次のとおりです。

- Python が USB ウェブカメラをデスクトップでネイティブに制御
- Flask で配信する HTML 画面に大きなプレビューを表示
- Python バックエンドが OpenCV で深度合成
- 完成後すぐに結果を表示し、JPEG で保存
- カメラ層を抽象化し、将来の Android bridge 用に同じインターフェイス契約を維持

## Rust ネイティブ版

[rust/](rust/) は Rust で書き直したデスクトップ版です。単一の exe、ネイティブウィンドウ、新しい合成アルゴリズム、16-bit 出力を備えています。ビルドと使い方は [rust/README.ja.md](rust/README.ja.md) を参照してください。Android アプリも同じ Rust コアを使います。以下は Python 版の説明です。

## インストール

```powershell
python -m pip install -r requirements.txt
```

## 起動

```powershell
python app.py
```

実行するとブラウザが自動で開き、[http://127.0.0.1:8000](http://127.0.0.1:8000) が表示されます。

## 使い方

1. USB ウェブカメラを接続します。
2. `python app.py` を実行します。
3. Python バックエンドからのライブプレビューがページに表示されます。
4. 操作パネルに検出したカメラの一覧が出るので、使うものを選びます。
5. `拍照張數 / Frame Count` スライダーで撮影枚数を決めます。現在の範囲は `1-80` です。
6. `合成模式 / Stacking Mode` で `模式 A / Balanced Blend` または `模式 B / Sharp Cut Fill` を選びます。
7. 両端を動かせる `焦距範圍 / Focus Range` バーで、開始と終了のピント位置を決めます。
8. ウェブカメラが OpenCV の手動フォーカスに対応していれば、`拍照並自動合成 / Capture & Stack` を押すとピントを自動で走査して合成します。
9. 結果が表示されたら、`儲存完成圖 / Save Result` または `放棄這張照片 / Discard Result` を押します。

## 現在の合成アルゴリズムの詳細

Python デスクトップ版とアップロード画像は同じ stacker を使い、実装は [focus_stacking.py](focus_stacking.py) にあります。Android アプリは [Rust コア](rust/README.ja.md)に移行したため、この節は当てはまりません。画面には 2 つのモードがあります。

- モード A：バランス融合。現在の既定モードです。ゴースト、影の縁、背景の濁り、黒点を優先して抑えます。
- モード B：鮮明さ優先。各画像の本当に鮮明な領域だけを使い、選ばれなかった場所には 1 枚のベース画像をそのまま残します。完全なマルチバンド融合は行いません。

まず A と B に共通する前処理を説明し、その後で 2 つの合成経路をそれぞれ説明します。

### 共通の前処理

1. 作業サイズの決定
   - すべての入力画像を、常に 1 枚目ではなく、選ばれた reference frame のサイズにそろえます。
   - 既定は `reference_strategy = AUTO` です。
     - `<= 3` 枚では、全体の細部量が最も多い画像を reference にする
     - それより多い場合は、列の中央付近で最も鮮明な画像を優先し、reference がピント範囲の両端に来ないようにする
   - 元画像が大きすぎる場合は、先に `max_output_edge` に従って縮小します。
   - 枚数が多いほど作業サイズをさらに下げ、メモリとピラミッドのコストを抑えます。
     - `21+` 枚：長辺は最大 `1152`
     - `32+` 枚：長辺は最大 `1080`
     - `48+` 枚：長辺は最大 `1024`

2. 全体の位置合わせ
   - Android manifest v3 では、まずフレームごとの physical camera、crop、intrinsics、distortion に従って各画像を同じ仮想カメラ画面へ undistort し、同時に validity mask を作ります。
   - グレースケール画像を `max_alignment_edge` 以内に縮小し、共有する細部だけを残して暗すぎる／明るすぎる領域を除く alignment mask を作ります。
   - 既定の alignment model は固定の `MOTION_EUCLIDEAN` ではなく `AFFINE` です。呼び出し側が `HOMOGRAPHY` を指定した場合、失敗すると `AFFINE -> EUCLIDEAN -> TRANSLATION` の順に戻します。既定の `AFFINE` が失敗した場合は `EUCLIDEAN -> TRANSLATION` に戻します。
   - レンズの metadata がある入力では、焦点距離の比から scale seed を作り、SIFT/AKAZE の特徴点マッチングと RANSAC を行い、最後に ECC で精密化します。metadata がない場合も、ブリージングを考慮した scale/translation seed を使います。
   - warp を適用した後、元の画像より本当に reference に近づいたかを masked residual で確認します。はっきりした改善がなければ、全体の warp を無理に適用しません。
   - v3 の経路では warp の境界を定数で埋め、validity mask を local flow、focus score、blend weight まで掛け続けます。出力は全フレームに共通する有効な長方形に切り抜くため、反射境界は合成に入りません。旧来の通常アップロードでは、互換性のために反射境界の動作を残しています。

3. 局所的な位置合わせの補正
   - 全体の位置合わせの後、局所的な残差を控えめに補正します。
   - これは dense optical flow ではありません。画面を重なり合う patch に分け、`phaseCorrelate()` で局所的なずれを推定し、多くの patch の結果を support-guided flow に累積します。
   - coarse-to-fine で進みます。許容される `local_alignment_max_shift` と画像サイズに応じて、`0.25x / 0.35x / 0.6x / 1.0x` の一部のスケールを自動で使います。各段階では前の flow で先に warp してから細かく修正します。
   - support coverage が十分で、局所 warp 後の masked residual が確かに下がった場合だけ、`local_alignment_strength` に従って元画像に混ぜ戻します。模様の少ない領域が過度に歪むのを防ぐためです。

4. 鮮明度の評価マップ
   - 各画像をグレースケールに変換し、軽い Gaussian blur をかけてから高周波エネルギーを計算します。
   - 評価は単一の Laplacian ではなく、次の組み合わせです。
     - `72%` Laplacian energy
     - `28%` Sobel gradient magnitude
   - 鮮明度マップをもう一度平滑化し、1 点のノイズで winner が変わるのを減らします。

5. 枚数が多いときの安定化
   - `20+` 枚をすべて一律に分割することはなくなりました。まず直接合成した場合のおおよその working set を見積もります。
   - segmented pipeline を使うのは、次のどれかに当てはまる場合だけです。
     - 枚数が非常に多い。現在の基準は `60+`
     - 合成の working set の見積もりが約 `700 MB` を超える
     - 直接の処理で実際に `MemoryError` が発生した
   - 分割処理では、ピント列を重なり合う chunk に分けてそれぞれ合成し、中間結果を第 2 段階で統合します。これは最後の安全策であり、既定の経路ではありません。

### 3 段階の高画質パイプライン（モード A）

1. RAW/DNG、適応的な追加撮影、フル解像度 Top-K
   - （Android に関する部分は Rust コアに移行する前の設計です）Android は CameraX 1.5 で、現在の物理カメラが `OUTPUT_FORMAT_RAW_JPEG` に対応するか確認します。対応していれば、各ピント位置でネイティブ JPEG と DNG を同時に出力し、`stack-and-raw` では DNG も保存します。スマホ内蔵の OpenCV がすべてのメーカーの DNG をデコードできるとは限らないため、合成には同じ露光のネイティブ JPEG を使い、DNG は後の RAW ワークフロー用に残します。信頼できない Bayer デコードを結果に混ぜることはありません。
   - フル解像度の素材は CameraX のネイティブ JPEG をそのまま使い、`JPEG -> Bitmap -> JPEG` の二重圧縮はしません。
   - 最初の撮影後、共通の focus measure で隣り合う焦点面の重なりを確認します。鮮明度に抜けがあれば、2 つの diopter の中間で最大 4 枚を追加撮影します。
   - 作業解像度は候補の推定だけに使います。フル解像度のストリーミング段階では、画素ごとに上位 3 つの素材を残します。確信度の高い領域は Top-1 の 1 フレームが担当し、不確実性の高い領域だけで Top-K を再び競わせるため、多数のフレームの平均で偽の鮮明さを作ることはありません。

2. 3D Focus Volume とエッジを考慮した深度マップ
   - 各鮮明度マップを実際の `LENS_FOCUS_DISTANCE` に沿って三次元の focus volume に並べ、まずピント軸方向の近傍で安定させてから、放物線のピーク補間で連続深度を推定します。
   - 不確実性には、1 位と 2 位の margin、ピークの曲率、信号の強さを合わせて使います。確信度の高い winner が平滑化で上書きされることはありません。
   - 確信度の低い深度だけを guided filter に通し、guide には reference 画像を使います。そのため深度は同じ材質の中で連続し、はっきりした物体の縁はまたぎません。この段階は主に、細切れの winner と小さなぼけの塊を取り除くためのものです。

3. ピント較正、Depth-aware Mesh Warp、PSF デコンボリューション
   - 撮影ごとに、各フレームで推定した拡大率、X/Y の中心のずれ、radial breathing 係数を、実際の diopter に対する二次曲線で較正します。ピントの傾向から外れた outlier は引き戻しますが、観測した回転とせん断は残します。
   - 較正後、元の lens-normalized frames から aligned frames、validity、focus maps、selection masks を作り直します。作業解像度でもフル解像度でも、同じ global/radial/local の幾何パラメーターを使います。
   - 局所の flow は先に滑らかな mesh に変換し、そのフレームのピントと連続深度の一致度で適用範囲を決めます。前景のずれの補正が背景に無理に適用されるのを防ぎます。
   - 合成後、輝度だけに控えめな Richardson-Lucy PSF デコンボリューションを 2 回かけます。PSF の強さは深度の勾配に応じて変わり、不確実性の高い領域では重みを下げ、色度は変えません。色のにじみとノイズの増幅を減らすためです。

Android とデスクトップは、以上のコアを今も同じ [focus_stacking.py](focus_stacking.py) で実行します。Android ではフル解像度の段階を memmap + halo tile のストリーミングに変えただけで、別の簡易アルゴリズムはありません。

## モード A / Balanced Blend

モード A の目標は、細部を保ちながら、ゴースト、影の縁、背景の濁り、黒点をできるだけ抑えることです。現在最も機能がそろい、最も慎重な経路です。

1. 判定マップの安定化
   - まず画素ごとに、鮮明度の 1 位と 2 位を求めます。
   - 1 位が 2 位をわずかに上回るだけなら raw winner をそのまま信用せず、近傍で平滑化した `stable_best_map` に戻します。
   - 焦点面が物体の境界をまたぐときに、画素単位で不規則に切り替わるのを防ぐのが目的です。

2. エッジに慎重な重みマスク
   - 各画像の winner mask に morphology close をかけ、途切れた穴を埋めます。
   - 同時に 3 種類のマスクを作ります。
     - `core_mask`：erosion 後の核となる領域。最も信頼できる内側だけを残す
     - `soft_mask`：元の winner mask をやわらかくしたもの
     - `expanded_soft_mask`：広げてからやわらかくした外側の遷移帯
   - 3 つをそのまま足すのではなく、`dominance` と `wide_dominance` で制御します。画像がその画素の近くにあっても、鮮明度で本当に 2 位に勝っていなければ spillover の重みを抑えます。
   - さらに、`ambiguity` と label の境界から `soft_conflict` を作り、あいまいな境界や 1 位と 2 位の差が小さい場所で、外側の融合帯をいっそう抑えます。

3. マルチバンド融合
   - モード A は単層の加重平均ではなく、Laplacian pyramid blending を行います。
   - 各画像の Laplacian pyramid と、各重みの Gaussian pyramid を作ります。
   - 層ごとに累積し、正規化してから再構成します。現在の実装は 1 枚ずつ累積し、すべてのピラミッドをメモリに置かないため、枚数が多くても安定します。
   - モード A の主な被写体の細部は、ほとんどがこの段階で残ります。

4. 細部の少ない背景の修復
   - 背景の一部がどの写真でも鮮明でない場合、複数の高周波残差をそのまま混ぜると、たいてい濁るだけです。
   - このとき位置合わせ済みの `temporal median fallback` を作り、`repair_mask` で細部の少ない領域を慎重な版へ引き戻します。
   - `repair_mask` は次を合わせて判断します。
     - `top_focus`
     - winner margin
     - 合成画像と fallback の明るさの差
   - そのため画像全体に一律にかけるのではなく、「すべての写真でぼけていて、重ね合わせで濁った」領域だけを直します。

5. 競合の強い境界の修復
   - 現在、ゴーストを抑えるうえで最も重要な段階です。
   - 次も計算します。
     - 平均画像に対する各画像の画素の食い違い `disagreement`
     - ピントの競争のあいまいさ `ambiguity`
     - 焦点面 label の境界の位置 `boundary`
   - 「境界の近く」「画像どうしの差が大きい」「1 位がはっきり勝っていない」を同時に満たす領域には、`edge_conflict_mask` を作ります。
   - これをより明確な `hard_conflict_transition_mask` に変換し、その場所を単一 winner label の合成へ引き戻します。2 つの縁が混ざり続けて、乱視のような二重像になるのを防ぎます。

6. 最後のシャープ化
   - 最後に軽い unsharp mask を 1 回だけかけます。
   - `repair_mask` と conflict repair の領域は保護し、抑えたばかりの黒点や二重の縁が再び強調されないようにします。

## モード B / Sharp Cut Fill

モード B の目標は、本当に鮮明な領域の細部をよりはっきり残し、鮮明でない領域はできるだけ 1 枚のベース画像のままにして、背景を何度も混ぜないことです。全体としてモード A より鋭くなりますが、winner の判定が正しいことへの依存も大きくなります。

1. Winner-first の判定マップ
   - まず `argmax(focus_maps)` から raw best map を得ます。
   - ただし raw map を完全には信用しません。枚数が多い場合や確信度の低い領域では、より安定した `stable_best_map` も作ります。
   - 現在の処理は次のとおりです。
     - 確信度の高い領域は raw winner を残す
     - 確信度の低い領域だけ安定版の label map に戻す
   - 次の両方を満たすためです。
     - 細部を平滑化しすぎない
     - 枚数が多くても winner が細切れに散らばらない

2. 確信度の高い選択領域の作成
   - 先に `reliable` 条件を作り、本当に十分鮮明な winner だけを選択領域に入れます。
   - 次を確認します。
     - `top_focus` が動的な `focus_floor` を上回るか
     - winner margin が `hard_margin` を超えるか
   - 枚数が多い場合は `focus_floor` と `hard_margin` を少し上げ、30、40、50 枚のときに各画像が細かな破片ばかりになるのを防ぎます。

3. 破片の整理と境目のやわらげ
   - 信頼できる winner mask に、まず morphology open/close をかけます。
   - 続いて connected components で小さすぎる孤立した破片を取り除きます。
   - その後、同じように次を作ります。
     - `core_mask`
     - `soft_mask`
     - `expanded_soft_mask`
   - ただしモード B の融合帯は A より狭く、`ambiguity` と boundary により敏感です。もともと「最も鮮明な素材だけを残す」方針だからです。
   - 実際には、モード B は境界で少しの overlap を許しますが、隣り合う winner がどちらも本当に十分鮮明な場所だけに限ります。

4. ベースとなる fallback 画像の選択
   - モード B は、モード A のように画像全体を完全にマルチバンド融合しません。
   - まず選ばれなかった領域を調べ、`uncovered_mask` を作ります。
   - uncovered の領域が少なければ、全体の平均鮮明度が最も高い画像を選びます。
   - uncovered の領域がはっきりある場合は、「その領域の中で見た目が temporal median に最も近い」画像をベースにします。
   - 枚数が多いときに、ベースの選択ミスで背景全体の色が偏る、明るさがおかしくなる、極端にぼけた 1 枚に引きずられる、といった危険を減らせます。

5. 正規化した加重合成
   - モード B も最終的には重みを付けますが、完全なマルチバンド融合ではありません。
   - 処理は次のとおりです。
     - fallback image に fallback weight を掛ける
     - selection mask に対応する鮮明な領域を 1 枚ずつ加える
     - 最後に total weight で割る
   - 初期の「1 枚ずつ直接重ねる」方法より安定し、境目に硬い切れ目が残りにくくなります。

6. 競合の強い境界の修復
   - モード B も同じ `edge_conflict_mask` を使います。
   - ただしモード A のような全体の融合には戻さず、`winner_composite` を作ります。
     - 選択済みの鮮明な領域は winner を残す
     - 選択されなかった領域は fallback を残す
   - そして競合の強い境界だけで、結果をこの `winner_composite` へ引き戻します。
   - 枚数が多い場合は hard repair を少し弱め、細かくても正しい detail edge まで消さないようにします。

7. 最後のシャープ化
   - モード B も軽い unsharp mask をかけます。
   - fallback 領域と conflict repair 領域は保護するため、シャープ化は実際には最終的に選ばれた鮮明な領域に集中します。

## A / B の違いのまとめ

- モード A は「エッジに慎重なマルチバンド融合」に近いです。
- モード B は「winner-first で鮮明な領域を選び、1 枚のベース画像で穴を埋める」方式に近いです。
- モード A が向く場合：
  - 背景がもともと乱雑で、濁りや黒点が出やすい
  - 被写体の境界が複雑
  - ゴーストと二重の輪郭を抑えることを優先したい
- モード B が向く場合：
  - 最も鮮明な領域をより鋭くしたい
  - ぼけた領域を何度も混ぜたくない
  - 鮮明でない領域に 1 枚のベース画像のやわらかなぼけが残ってもよい

## 自動パラメーター調整

モードの選択で決まるのは融合の方針だけです。A と B のどちらも、撮影枚数に応じてパラメーターが自動で切り替わります。基本の考え方は次のとおりです。

- 枚数が少ない：焦点面の間隔が大きく winner を誤りやすいため、margin を高く、decision kernel を大きく、局所の位置合わせを強くする。
- 枚数が中程度：細部の保持と安定性のバランスを取る。
- 枚数が多い：ピラミッドの層数と作業サイズを下げ、成功率と安定性を優先する。

現在の `StackingConfig()` の既定値を基準にした、実際の切り替え表は次のとおりです。外部で一部の項目を高く設定した場合、高い方の値が残ることがあり、必ずしもこの表ですべて上書きされるわけではありません。

- `<= 3` 枚
  - `focus_confidence_margin = 0.34`
  - `mask_blur_sigma = 2.6`
  - `decision_kernel_size = 15`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 11`
  - `edge_guard_confidence_power = 2.2`
  - `local_alignment_strength = 0.96`
  - `local_alignment_max_shift = 8.4 px`
- `4-5` 枚
  - `focus_confidence_margin = 0.28`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 13`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 9`
  - `edge_guard_confidence_power = 2.0`
  - `local_alignment_strength = 0.88`
  - `local_alignment_max_shift = 7.0 px`
- `6-8` 枚
  - `focus_confidence_margin = 0.22`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 11`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.8`
  - `local_alignment_strength = 0.76`
  - `local_alignment_max_shift = 5.4 px`
- `9-16` 枚
  - `focus_confidence_margin = 0.16`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.6`
  - `local_alignment_strength = 0.60`
  - `local_alignment_max_shift = 4.0 px`
- `17-24` 枚
  - `focus_confidence_margin = 0.18`
  - `mask_blur_sigma = 2.28`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.45`
  - `local_alignment_strength = 0.52`
  - `local_alignment_max_shift = 3.0 px`
- `25-32` 枚
  - `focus_confidence_margin = 0.17`
  - `mask_blur_sigma = 2.3`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.42`
  - `local_alignment_strength = 0.48`
  - `local_alignment_max_shift = 2.8 px`
- `>= 33` 枚
  - `focus_confidence_margin = 0.15`
  - `mask_blur_sigma = 2.2`
  - `decision_kernel_size = 7`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 5`
  - `edge_guard_confidence_power = 1.3`
  - `local_alignment_strength = 0.42`
  - `local_alignment_max_shift = 2.2 px`

`focus_confidence_margin` は「1 位が 2 位よりどれだけ鮮明なら、そのまま勝ちとするか」と考えてください。値が高いほど慎重になり、縁のゴーストを拾いにくくなりますが、境目の細部が少し失われることがあります。

`edge_guard_core_kernel_size`、`edge_guard_confidence_power`、`mask_blur_sigma` は主に、マスクの境目の慎重さと遷移の幅を決めます。

`local_alignment_strength` と `local_alignment_max_shift` は、局所的な残差の位置合わせの強さを決めます。枚数が少ないときは各画像のピントの差が大きく、境界のずれも目立つため、値が高くなります。枚数が多いときは局所的な歪みを避けるため低くなります。

## 現在の構成

- [focus_stacking.py](focus_stacking.py)
  共用の stacking コア
- [camera_adapters/desktop.py](camera_adapters/desktop.py)
  デスクトップで USB ウェブカメラをネイティブ制御
- [camera_adapters/android.py](camera_adapters/android.py)
  Android カメラ backend の骨組み
- [web/camera-provider.js](web/camera-provider.js)
  フロントエンドの platform provider 抽象層
- [platforms/android/BRIDGE_CONTRACT.md](platforms/android/BRIDGE_CONTRACT.md)
  Android のカメラ一覧、レンズ切り替え、bridge のデータ契約（中国語）

## USB ウェブカメラのピント設定

OpenCV の `CAP_PROP_FOCUS` への対応は、ウェブカメラによって大きく異なります。ピント範囲を自動で判定できない場合は、環境変数で指定できます。

```powershell
$env:FOCUS_STACK_FOCUS_MIN="0"
$env:FOCUS_STACK_FOCUS_MAX="255"
python app.py
```

その他の設定：

```powershell
$env:FOCUS_STACK_CAMERA_INDEX="0"
$env:FOCUS_STACK_MAX_CAMERA_INDEX="5"
$env:FOCUS_STACK_PREVIEW_WIDTH="1280"
$env:FOCUS_STACK_PREVIEW_HEIGHT="960"
$env:FOCUS_STACK_SETTLE_MS="180"
$env:FOCUS_STACK_PREVIEW_FPS="24"
$env:FOCUS_STACK_PREVIEW_JPEG_QUALITY="78"
$env:FOCUS_STACK_PREVIEW_MAX_EDGE="960"
python app.py
```

## Android アプリ

Android アプリは、撮影からフル解像度の合成までをスマホ本体で行えます。

- HTML/JS 側で provider を切り替えられる
- Android の `platforms/android-app` は WebView + CameraX/Camera2 を使用
- `window.FocusStackAndroid` bridge は、エラーのラップと、レンズの一覧／切り替え／状態の返送に対応
- Android の `captureStack()` は、手動フォーカスの段階移動、複数枚撮影、Rust 合成コアに接続済み。Rust デスクトップ版と同じで、Python は含まない
- レンズが公開 Camera2 の機能情報で手ブレ補正への対応を示す場合は OIS を優先して有効にし、それ以外は preview / electronic stabilization を使う
- レンズ一覧に焦点距離、最短撮影距離、「望遠マクロ候補」（長焦微距候選）の表示が付き、Xperia 1 VI のような機種で適切なレンズを選びやすい
- focus sweep の開始前に physical camera、zoom/crop、AE/AWB を固定する。`LENS_STATE_STATIONARY` で、実測の focus distance に達してから 1 枚ずつ撮影し、レンズや crop／焦点距離の切り替わりを検出するとその組を直ちに中止する
- 対応するレンズでは DNG とネイティブ JPEG を同時に撮影。RAW に対応しないレンズでは安全にネイティブ JPEG に戻り、合成には影響しない
- 既定ではフル解像度のネイティブ JPEG を合成。RAW 対応レンズでは DNG の合成も選べ、1 枚ずつ読み込む。スマホのメモリが足りないときだけ自動で縮小し、診断ログに記録する
- 最初の撮影後、ピントの間隔が広すぎる場所を見つけ、最大 4 枚を追加撮影する
- 位置合わせ、ピント分布、融合の進み具合を随時更新する

Android プロジェクトの説明は [platforms/android-app/README.md](platforms/android-app/README.md)（中国語）を参照してください。

## 制限

- ネイティブにピントを走査できるかは、USB ウェブカメラのドライバーが OpenCV を通じて `CAP_PROP_FOCUS` を公開しているかによる
- オートフォーカスの状態しか返さず、手動の段階移動が安定しないウェブカメラもある
- カメラのピント範囲を自動で判定できない場合は、`FOCUS_STACK_FOCUS_MIN` と `FOCUS_STACK_FOCUS_MAX` を手動で設定する必要がある
- 撮影中は被写体とカメラをできるだけ動かさない
- Android の仕上がりも、撮影中に被写体が動かないかどうかに左右される。平行移動、拡大縮小、ブリージング、局所的な残差は補正できるが、撮影中に動いたり隠れたりした内容は復元できない
