# Focus Stack Studio

[繁體中文](README.md) · [English](README.en.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

Python과 HTML로 만든 포커스 스태킹(초점 합성) 프로토타입입니다. 현재 구성은 다음과 같습니다.

- Python이 데스크톱에서 USB 웹캠을 네이티브로 제어
- Flask로 제공하는 HTML 화면에 큰 미리 보기 표시
- Python 백엔드가 OpenCV로 초점 합성
- 완성 후 결과를 바로 표시하고 JPEG로 저장
- 카메라 계층을 추상화해 앞으로의 Android bridge를 위한 같은 인터페이스 계약 유지

## Rust 네이티브 버전

[rust/](rust/)는 Rust로 다시 만든 데스크톱 버전입니다. 단일 exe, 네이티브 창, 완전히 새로운 합성 알고리즘, 16-bit 출력을 갖추었습니다. 빌드와 사용 방법은 [rust/README.ko.md](rust/README.ko.md)를 참고하세요. Android 앱도 같은 Rust 코어를 씁니다. 아래는 Python 버전에 대한 설명입니다.

## 설치

```powershell
python -m pip install -r requirements.txt
```

## 시작

```powershell
python app.py
```

실행하면 브라우저가 자동으로 열리고 [http://127.0.0.1:8000](http://127.0.0.1:8000)으로 이동합니다.

## 사용 방법

1. USB 웹캠을 연결합니다.
2. `python app.py`를 실행합니다.
3. 웹 페이지에 Python 백엔드가 제공하는 실시간 미리 보기가 나타납니다.
4. 제어판에 감지된 카메라 목록이 먼저 나오므로 사용할 것을 고릅니다.
5. `拍照張數 / Frame Count` 슬라이더로 촬영 장수를 정합니다. 현재 범위는 `1-80`입니다.
6. `合成模式 / Stacking Mode`에서 `模式 A / Balanced Blend` 또는 `模式 B / Sharp Cut Fill`을 고릅니다.
7. 양 끝을 움직이는 `焦距範圍 / Focus Range` 막대로 시작 초점과 끝 초점을 정합니다.
8. 웹캠이 OpenCV 수동 초점 제어를 지원하면 `拍照並自動合成 / Capture & Stack`을 눌러 초점을 자동으로 훑고 합성합니다.
9. 결과가 나오면 `儲存完成圖 / Save Result` 또는 `放棄這張照片 / Discard Result`를 누릅니다.

## 현재 합성 알고리즘 상세 설명

Python 데스크톱 버전과 업로드한 이미지는 같은 stacker를 쓰며 [focus_stacking.py](focus_stacking.py)에 구현되어 있습니다. Android 앱은 [Rust 코어](rust/README.ko.md)로 바뀌었으므로 이 절은 해당하지 않습니다. 화면에는 두 가지 모드가 있습니다.

- 모드 A: 균형 융합. 현재 기본 모드이며 고스트, 그림자 테두리, 배경의 지저분한 신호, 검은 점을 우선 억제합니다.
- 모드 B: 선명도 우선. 이미지마다 정말로 가장 선명한 영역만 쓰고, 선택되지 않은 곳은 바탕 이미지 한 장을 그대로 유지합니다. 전체 다중 대역 융합은 하지 않습니다.

먼저 A와 B가 함께 하는 전처리를 설명하고, 이어서 두 합성 경로를 각각 설명합니다.

### 공통 전처리

1. 작업 크기 결정
   - 모든 입력 이미지를 항상 첫 번째 장이 아니라 선택된 reference frame의 크기에 맞춥니다.
   - 기본값은 `reference_strategy = AUTO`입니다.
     - `<= 3`장이면 전체 세부 정보가 가장 많은 이미지를 reference로 선택
     - 장수가 더 많으면 순서의 가운데 부근에서 가장 선명한 이미지를 우선해 reference가 초점 범위의 양 끝에 놓이지 않게 함
   - 원본이 너무 크면 먼저 `max_output_edge`에 따라 줄입니다.
   - 장수가 많을수록 작업 크기를 더 낮춰 메모리와 피라미드 비용이 지나치게 커지지 않게 합니다.
     - `21+`장: 긴 변 최대 `1152`
     - `32+`장: 긴 변 최대 `1080`
     - `48+`장: 긴 변 최대 `1024`

2. 전역 정렬
   - Android manifest v3은 먼저 프레임별 physical camera, crop, intrinsics, distortion에 따라 모든 이미지를 같은 가상 카메라 화면으로 undistort하고 동시에 validity mask를 만듭니다.
   - 회색조 이미지를 `max_alignment_edge` 이내로 줄이고, 공유하는 세부 정보만 남기며 너무 어둡거나 밝은 영역을 제외하는 alignment mask를 만듭니다.
   - 기본 alignment model은 고정된 `MOTION_EUCLIDEAN`이 아니라 `AFFINE`입니다. 호출하는 쪽에서 `HOMOGRAPHY`를 지정했을 때 실패하면 `AFFINE -> EUCLIDEAN -> TRANSLATION` 순서로 물러납니다. 기본 `AFFINE`이 실패하면 `EUCLIDEAN -> TRANSLATION`으로 물러납니다.
   - 렌즈 metadata가 있는 입력은 초점 거리 비율로 scale seed를 만들고 SIFT/AKAZE 특징점 매칭과 RANSAC을 한 뒤 마지막에 ECC로 정밀하게 맞춥니다. metadata가 없어도 브리딩을 고려한 scale/translation seed를 유지합니다.
   - warp를 적용한 뒤 원래 이미지보다 실제로 reference에 더 가까워졌는지 masked residual로 검사합니다. 뚜렷한 개선이 없으면 전역 warp를 억지로 적용하지 않습니다.
   - v3 경로는 warp 경계를 상수로 채우고 validity mask를 local flow, focus score, blend weight까지 계속 곱합니다. 출력은 모든 프레임에 공통인 유효 직사각형으로 잘라 반사 경계가 합성에 들어가지 않게 합니다. 이전의 일반 업로드는 호환을 위해 반사 경계 동작을 유지합니다.

3. 국부 정렬 보정
   - 전역 정렬 뒤에 국부 잔차를 보수적으로 한 번 더 보정합니다.
   - 이 단계는 dense optical flow가 아닙니다. 화면을 겹치는 patch로 나누고 `phaseCorrelate()`로 국부 이동을 추정한 뒤 여러 patch의 결과를 support-guided flow로 누적합니다.
   - coarse-to-fine으로 진행합니다. 허용된 `local_alignment_max_shift`와 이미지 크기에 따라 `0.25x / 0.35x / 0.6x / 1.0x` 중 일부 배율을 자동으로 씁니다. 각 단계는 앞 단계의 flow로 먼저 warp한 뒤 세밀하게 고칩니다.
   - support coverage가 충분하고 국부 warp 뒤 masked residual이 확실히 낮아질 때만 `local_alignment_strength`로 조절해 원본에 다시 섞습니다. 무늬가 적은 영역이 지나치게 뒤틀리는 것을 막기 위해서입니다.

4. 선명도 평가 맵
   - 이미지를 회색조로 바꾸고 가볍게 Gaussian blur를 준 뒤 고주파 에너지를 계산합니다.
   - 단일 Laplacian만 보지 않고 다음을 합쳐 평가합니다.
     - `72%` Laplacian energy
     - `28%` Sobel gradient magnitude
   - 선명도 맵을 한 번 더 평활화해 한 점의 노이즈로 winner가 바뀌는 일을 줄입니다.

5. 장수가 많을 때의 안정화
   - 이제 `20+`장을 모두 똑같이 나누지 않습니다. 먼저 바로 합성할 때의 대략적인 working set을 추정합니다.
   - 다음 중 하나에 해당할 때만 segmented pipeline을 씁니다.
     - 장수가 매우 많음. 현재 기준은 `60+`
     - 합성 working set 추정값이 약 `700 MB`를 넘음
     - 바로 합성하다가 실제로 `MemoryError`가 발생함
   - 분할 과정은 초점 순서를 겹치는 chunk로 나눠 각각 합성한 뒤 중간 결과를 두 번째 단계에서 합칩니다. 마지막 안전장치이며 기본 경로가 아닙니다.

### 3단계 고화질 파이프라인(모드 A)

1. RAW/DNG, 적응형 추가 촬영, 전체 해상도 Top-K
   - (Android 관련 부분은 Rust 코어로 바꾸기 전의 설계입니다) Android는 CameraX 1.5로 현재 물리 카메라가 `OUTPUT_FORMAT_RAW_JPEG`를 지원하는지 확인합니다. 지원하면 초점마다 원본 JPEG와 DNG를 함께 출력하며 `stack-and-raw`는 DNG도 저장합니다. 휴대폰에 내장된 OpenCV가 모든 제조사의 DNG를 디코딩한다고 보장할 수 없으므로 현재 합성에는 같은 노출의 원본 JPEG를 쓰고 DNG는 이후 RAW 작업용으로 남깁니다. 믿을 수 없는 Bayer 디코딩을 결과물에 섞지 않습니다.
   - 전체 해상도 소스는 CameraX 원본 JPEG를 그대로 유지하며 `JPEG -> Bitmap -> JPEG` 이중 압축을 거치지 않습니다.
   - 첫 촬영 뒤 공용 focus measure로 이웃한 초점면이 충분히 겹치는지 검사합니다. 선명도에 빈틈이 있으면 두 diopter의 중간 지점에서 최대 4장을 추가로 촬영합니다.
   - 작업 해상도는 후보를 추정하는 데만 씁니다. 전체 해상도 스트리밍 단계에서는 픽셀마다 상위 세 소스를 남깁니다. 신뢰도가 높은 영역은 Top-1 한 프레임이 맡고 불확실성이 높은 영역에서만 Top-K가 다시 경쟁하므로, 여러 프레임을 평균해 가짜 선명함을 만들지 않습니다.

2. 3D Focus Volume과 경계를 고려한 깊이 맵
   - 선명도 맵을 실제 `LENS_FOCUS_DISTANCE`에 따라 3차원 focus volume으로 배열하고, 먼저 초점 축 방향의 이웃으로 안정화한 뒤 포물선 피크 보간으로 연속 깊이를 추정합니다.
   - 불확실성은 1위와 2위의 margin, 피크 곡률, 신호 강도를 함께 씁니다. 신뢰도가 높은 winner는 평활화로 덮어쓰지 않습니다.
   - 신뢰도가 낮은 깊이만 guided filter에 넣고 guide로 reference 이미지를 씁니다. 그래서 깊이가 같은 재질 안에서는 이어지지만 뚜렷한 물체 경계는 넘지 않습니다. 이 단계는 주로 잘게 흩어진 winner와 작은 흐림 덩어리를 없애는 데 씁니다.

3. 초점 보정, Depth-aware Mesh Warp, PSF 디컨볼루션
   - 촬영마다 프레임에서 추정한 배율, X/Y 중심 이동, radial breathing 계수를 실제 diopter에 대한 2차 곡선으로 보정합니다. 초점 추세에서 벗어난 outlier는 끌어당기되 관측된 회전과 전단은 유지합니다.
   - 보정이 끝나면 원래의 lens-normalized frames에서 aligned frames, validity, focus maps, selection masks를 다시 만듭니다. 작업 해상도와 전체 해상도 모두 같은 global/radial/local 기하 매개변수를 적용합니다.
   - 국부 flow를 먼저 매끄러운 mesh로 바꾸고, 그 프레임의 초점과 연속 깊이가 일치하는 정도로 적용 범위를 조절합니다. 전경의 이동 보정이 배경에 억지로 적용되는 것을 막습니다.
   - 합성 뒤 밝기에만 보수적인 Richardson-Lucy PSF 디컨볼루션을 2번 적용합니다. PSF 강도는 깊이 기울기에 따라 바뀌고, 불확실성이 높은 영역은 가중치를 낮추며, 색도는 건드리지 않습니다. 색 번짐과 노이즈 증폭을 줄이기 위해서입니다.

Android와 데스크톱은 여전히 같은 [focus_stacking.py](focus_stacking.py)로 위의 코어를 실행합니다. Android는 전체 해상도 단계만 memmap + halo tile 스트리밍으로 바꾸었을 뿐 따로 낮춘 알고리즘은 없습니다.

## 모드 A / Balanced Blend

모드 A의 목표는 세부 정보를 유지하면서 고스트, 그림자 테두리, 배경의 지저분한 신호, 검은 점을 최대한 억제하는 것입니다. 현재 기능이 가장 완전하고 가장 보수적인 경로입니다.

1. 판정 맵 안정화
   - 먼저 픽셀마다 선명도 1위와 2위를 구합니다.
   - 1위가 2위보다 조금만 나으면 raw winner를 그대로 믿지 않고 이웃으로 평활화한 `stable_best_map`으로 물러납니다.
   - 초점면이 물체 경계를 넘을 때 픽셀 단위로 어지럽게 바뀌지 않게 하려는 것입니다.

2. 경계에 보수적인 가중치 마스크
   - 이미지마다 winner mask에 morphology close를 적용해 끊긴 구멍을 메웁니다.
   - 동시에 세 가지 마스크를 만듭니다.
     - `core_mask`: erosion을 거친 핵심 영역. 가장 믿을 수 있는 안쪽만 남김
     - `soft_mask`: 원래 winner mask를 부드럽게 한 것
     - `expanded_soft_mask`: 넓힌 뒤 부드럽게 한 바깥쪽 전이 띠
   - 셋을 그대로 더하지 않고 `dominance`와 `wide_dominance`로 조절합니다. 이미지가 그 픽셀 가까이에 있어도 선명도에서 실제로 2위를 이기지 못했다면 spillover 가중치를 낮춥니다.
   - 또한 `ambiguity`와 label 경계로 `soft_conflict`를 만들어, 모호한 경계나 1위와 2위의 차이가 너무 작은 곳에서 바깥쪽 융합 띠를 더 억제합니다.

3. 다중 대역 융합
   - 모드 A는 단일 층 가중 평균이 아니라 Laplacian pyramid blending을 합니다.
   - 이미지마다 Laplacian pyramid를, 가중치마다 Gaussian pyramid를 만듭니다.
   - 층마다 누적한 뒤 정규화하고 마지막에 재구성합니다. 현재 구현은 한 장씩 누적하며 모든 피라미드를 메모리에 두지 않으므로 장수가 많아도 더 안정적입니다.
   - 모드 A의 주요 피사체 세부 정보는 대부분 이 단계에서 보존됩니다.

4. 세부 정보가 적은 배경 복구
   - 배경 일부가 모든 사진에서 제대로 선명하지 않다면 여러 장의 고주파 잔차를 바로 섞어도 대개 지저분해질 뿐입니다.
   - 이때 정렬된 `temporal median fallback`을 만들고 `repair_mask`로 세부 정보가 적은 영역을 보수적인 버전 쪽으로 끌어당깁니다.
   - `repair_mask`는 다음을 함께 봅니다.
     - `top_focus`
     - winner margin
     - 합성 이미지와 fallback의 밝기 차이
   - 따라서 화면 전체에 똑같이 적용하지 않고 "모든 사진에서 흐리며 겹쳐 합성하면서 지저분해진" 영역만 고칩니다.

5. 충돌이 심한 경계 복구
   - 현재 고스트를 억제하는 데 가장 중요한 단계입니다.
   - 시스템은 다음도 계산합니다.
     - 평균 이미지에 대한 각 이미지의 픽셀 불일치 `disagreement`
     - 초점 경쟁의 모호함 `ambiguity`
     - 초점면 label의 경계 위치 `boundary`
   - "경계 근처", "이미지끼리 차이가 큼", "1위가 뚜렷하게 이기지 못함"을 동시에 만족하는 영역에는 `edge_conflict_mask`를 만듭니다.
   - 이것을 더 단호한 `hard_conflict_transition_mask`로 바꿔 그곳을 단일 winner label 합성 쪽으로 끌어당깁니다. 두 경계가 계속 섞여 난시처럼 보이는 이중상이 되는 것을 막습니다.

6. 마지막 선명화
   - 마지막에 가벼운 unsharp mask를 한 번만 적용합니다.
   - `repair_mask`와 conflict repair 영역은 보호해, 방금 억제한 검은 점이나 이중 경계가 다시 커지지 않게 합니다.

## 모드 B / Sharp Cut Fill

모드 B의 목표는 정말로 선명한 영역의 세부 정보를 더 단호하게 유지하고, 선명하지 않은 영역은 되도록 바탕 이미지 한 장으로 두어 배경을 여러 번 섞지 않는 것입니다. 전체적으로 모드 A보다 날카롭지만 winner 판정이 정확해야 하는 정도도 더 큽니다.

1. Winner-first 판정 맵
   - 먼저 `argmax(focus_maps)`에서 raw best map을 얻습니다.
   - 하지만 모드 B도 raw map을 완전히 믿지는 않습니다. 장수가 많거나 신뢰도가 낮은 영역에서는 더 안정적인 `stable_best_map`도 만듭니다.
   - 현재 방식은 다음과 같습니다.
     - 신뢰도가 높은 영역은 raw winner 유지
     - 신뢰도가 낮은 영역만 안정된 label map으로 물러남
   - 다음을 함께 만족하기 위해서입니다.
     - 세부 정보를 지나치게 평활화하지 않음
     - 장수가 많아도 winner가 조각조각 흩어지지 않음

2. 신뢰도가 높은 선택 영역 만들기
   - 모드 B는 먼저 `reliable` 조건을 만들어 정말 충분히 선명한 winner만 선택 영역에 넣습니다.
   - 다음을 함께 봅니다.
     - `top_focus`가 동적 `focus_floor`보다 높은지
     - winner margin이 `hard_margin`을 넘는지
   - 장수가 많으면 `focus_floor`와 `hard_margin`을 조금 더 높여 30, 40, 50장일 때 이미지마다 잘은 조각만 나뉘지 않게 합니다.

3. 조각 정리와 이음부 완화
   - 믿을 수 있는 winner mask에 먼저 morphology open/close를 적용합니다.
   - 이어서 connected components로 너무 작은 외딴 조각을 없앱니다.
   - 그런 다음 똑같이 다음을 만듭니다.
     - `core_mask`
     - `soft_mask`
     - `expanded_soft_mask`
   - 다만 모드 B의 융합 띠는 A보다 좁고 `ambiguity`와 boundary에 더 민감합니다. 원래 "가장 선명한 소스만 남기는" 방식이기 때문입니다.
   - 실제로는 모드 B가 경계에서 약간의 overlap을 허용하지만, 이웃한 winner가 모두 정말 충분히 선명한 곳에만 있다고 이해하면 됩니다.

4. 단일 바탕 fallback 이미지 선택
   - 모드 B는 모드 A처럼 이미지 전체를 완전히 다중 대역으로 융합하지 않습니다.
   - 먼저 선택되지 않은 영역을 찾아 `uncovered_mask`를 만듭니다.
   - uncovered 영역이 적으면 전체 평균 선명도가 가장 높은 이미지를 바로 고릅니다.
   - uncovered 영역이 뚜렷하게 있으면 "그 영역 안에서 겉모습이 temporal median에 가장 가까운" 이미지를 바탕으로 고릅니다.
   - 장수가 많을 때 바탕을 잘못 골라 배경 전체의 색이 치우치거나, 밝기가 이상해지거나, 극도로 흐린 한 장에 끌려가는 위험을 줄입니다.

5. 정규화된 가중 합성
   - 모드 B도 결국 가중치를 쓰지만 완전한 다중 대역 융합은 아닙니다.
   - 과정은 다음과 같습니다.
     - 먼저 fallback image에 fallback weight를 곱함
     - selection mask에 해당하는 선명한 영역을 한 장씩 더함
     - 마지막에 total weight로 나눔
   - 초기의 "한 장씩 바로 덮는" 방식보다 안정적이고 이음부에 딱딱한 절단 자국이 덜 남습니다.

6. 충돌이 심한 경계 복구
   - 모드 B도 같은 `edge_conflict_mask`를 씁니다.
   - 다만 모드 A처럼 전체 융합으로 물러나지 않고 `winner_composite`를 만듭니다.
     - 선택된 선명한 영역은 winner 유지
     - 선택되지 않은 영역은 fallback 유지
   - 그런 다음 충돌이 심한 경계에서만 결과를 이 `winner_composite` 쪽으로 끌어당깁니다.
   - 장수가 많으면 이 hard repair의 강도를 조금 낮춰, 가늘지만 올바른 detail edge까지 지우지 않게 합니다.

7. 마지막 선명화
   - 모드 B도 가벼운 unsharp mask를 적용합니다.
   - 다만 fallback 영역과 conflict repair 영역은 보호하므로 선명화는 실제로 최종 선택된 선명한 영역에 집중됩니다.

## A / B 두 모드의 차이 요약

- 모드 A는 "경계에 보수적인 다중 대역 융합"에 가깝습니다.
- 모드 B는 "winner-first로 선명한 영역을 고르고 바탕 이미지 한 장으로 빈 곳을 채우는" 방식에 가깝습니다.
- 모드 A가 더 적합한 경우:
  - 배경이 원래 어지러워 지저분한 신호나 검은 점이 생기기 쉬움
  - 피사체 경계가 복잡함
  - 고스트와 이중 윤곽 억제를 우선하고 싶음
- 모드 B가 더 적합한 경우:
  - 가장 선명한 영역을 더 날카롭게 하고 싶음
  - 흐린 영역을 모두 반복해서 섞고 싶지 않음
  - 선명하지 않은 영역이 바탕 이미지 한 장의 부드러운 흐림을 유지해도 괜찮음

## 자동 매개변수 조정 규칙

모드 선택은 융합 전략만 정합니다. A와 B 모두 촬영 장수에 따라 매개변수가 자동으로 바뀝니다. 기본 원칙은 다음과 같습니다.

- 장수가 적을 때: 초점면 간격이 커 winner를 잘못 고르기 쉬우므로 margin을 높이고 decision kernel을 키우며 국부 정렬을 강하게 합니다.
- 장수가 중간일 때: 세부 정보 유지와 안정성의 균형을 맞춥니다.
- 장수가 많을 때: 피라미드 층수와 작업 크기를 낮춰 성공률과 안정성을 우선합니다.

현재 `StackingConfig()`의 기본값을 기준으로 한 실제 자동 전환표는 다음과 같습니다. 외부에서 일부 필드를 더 높게 설정하면 일부 매개변수는 더 높은 값을 유지하므로 이 표가 항상 모두 덮어쓰지는 않습니다.

- `<= 3`장
  - `focus_confidence_margin = 0.34`
  - `mask_blur_sigma = 2.6`
  - `decision_kernel_size = 15`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 11`
  - `edge_guard_confidence_power = 2.2`
  - `local_alignment_strength = 0.96`
  - `local_alignment_max_shift = 8.4 px`
- `4-5`장
  - `focus_confidence_margin = 0.28`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 13`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 9`
  - `edge_guard_confidence_power = 2.0`
  - `local_alignment_strength = 0.88`
  - `local_alignment_max_shift = 7.0 px`
- `6-8`장
  - `focus_confidence_margin = 0.22`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 11`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.8`
  - `local_alignment_strength = 0.76`
  - `local_alignment_max_shift = 5.4 px`
- `9-16`장
  - `focus_confidence_margin = 0.16`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.6`
  - `local_alignment_strength = 0.60`
  - `local_alignment_max_shift = 4.0 px`
- `17-24`장
  - `focus_confidence_margin = 0.18`
  - `mask_blur_sigma = 2.28`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.45`
  - `local_alignment_strength = 0.52`
  - `local_alignment_max_shift = 3.0 px`
- `25-32`장
  - `focus_confidence_margin = 0.17`
  - `mask_blur_sigma = 2.3`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.42`
  - `local_alignment_strength = 0.48`
  - `local_alignment_max_shift = 2.8 px`
- `>= 33`장
  - `focus_confidence_margin = 0.15`
  - `mask_blur_sigma = 2.2`
  - `decision_kernel_size = 7`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 5`
  - `edge_guard_confidence_power = 1.3`
  - `local_alignment_strength = 0.42`
  - `local_alignment_max_shift = 2.2 px`

`focus_confidence_margin`은 "1위가 2위보다 얼마나 더 선명해야 바로 이기는지"로 이해하면 됩니다. 값이 높을수록 알고리즘이 보수적이어서 경계의 고스트를 덜 고르지만 이음부의 세부 정보를 조금 잃을 수 있습니다.

`edge_guard_core_kernel_size`, `edge_guard_confidence_power`, `mask_blur_sigma`는 주로 마스크 이음부의 보수적인 정도와 전이 폭을 조절합니다.

`local_alignment_strength`와 `local_alignment_max_shift`는 국부 잔차 정렬의 강도를 조절합니다. 장수가 적으면 사진마다 초점 차이가 크고 경계의 이동도 더 눈에 띄므로 두 값이 높아집니다. 장수가 많으면 국부 왜곡을 피하려고 낮아집니다.

## 현재 구조

- [focus_stacking.py](focus_stacking.py)
  공용 stacking 코어
- [camera_adapters/desktop.py](camera_adapters/desktop.py)
  데스크톱 네이티브 USB 웹캠 제어
- [camera_adapters/android.py](camera_adapters/android.py)
  Android 카메라 backend 골격
- [web/camera-provider.js](web/camera-provider.js)
  프런트엔드의 platform provider 추상 계층
- [platforms/android/BRIDGE_CONTRACT.md](platforms/android/BRIDGE_CONTRACT.md)
  Android 카메라 목록, 렌즈 전환, bridge 데이터 계약(중국어)

## USB 웹캠 초점 설정

OpenCV의 `CAP_PROP_FOCUS` 지원 정도는 웹캠마다 크게 다릅니다. 초점 범위를 자동으로 판정할 수 없으면 환경 변수로 지정할 수 있습니다.

```powershell
$env:FOCUS_STACK_FOCUS_MIN="0"
$env:FOCUS_STACK_FOCUS_MAX="255"
python app.py
```

그 밖의 설정:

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

## Android 앱

Android 앱은 촬영부터 전체 해상도 합성까지 휴대폰에서 바로 할 수 있습니다.

- HTML/JS 쪽에서 provider 전환 가능
- Android `platforms/android-app`은 WebView + CameraX/Camera2 사용
- `window.FocusStackAndroid` bridge는 오류 래핑과 렌즈 목록／전환／상태 반환에 연결됨
- Android `captureStack()`은 수동 초점 단계 이동, 여러 장 촬영, Rust 합성 코어에 연결됨. Rust 데스크톱 버전과 같으며 Python은 포함하지 않음
- 렌즈가 공개 Camera2 기능 정보로 손떨림 보정 지원을 알리면 기본으로 OIS를 우선 켜고, 아니면 preview / electronic stabilization으로 물러남
- 렌즈 목록에 초점 거리, 최단 초점 거리, "망원 매크로 후보"(長焦微距候選) 표시가 있어 Xperia 1 VI 같은 기종에서 알맞은 렌즈를 고르기 쉬움
- focus sweep을 시작하기 전에 physical camera, zoom/crop, AE/AWB를 고정함. `LENS_STATE_STATIONARY`이고 실측 focus distance가 목표에 이른 뒤에만 한 장씩 촬영하며, 렌즈나 crop／초점 거리 전환을 감지하면 그 세트를 바로 중단함
- 지원하는 렌즈는 DNG와 원본 JPEG를 함께 촬영함. RAW를 지원하지 않는 렌즈는 안전하게 원본 JPEG로 물러나며 합성에는 영향이 없음
- 기본으로 전체 해상도 원본 JPEG를 합성하고, RAW 지원 렌즈는 DNG 합성으로 바꿀 수 있으며 한 장씩 읽음. 휴대폰 메모리가 부족할 때만 자동으로 줄이고 진단 기록에 남김
- 첫 촬영 뒤 초점 간격이 너무 넓은 위치를 찾아 최대 4장을 추가 촬영
- 정렬, 초점 분포, 융합 진행 상황을 계속 갱신

Android 프로젝트 설명은 [platforms/android-app/README.md](platforms/android-app/README.md)(중국어)를 참고하세요.

## 제한 사항

- 네이티브로 초점을 훑을 수 있는지는 USB 웹캠 드라이버가 OpenCV를 통해 `CAP_PROP_FOCUS`를 공개하는지에 달려 있음
- 일부 웹캠은 자동 초점 상태만 제공하며 수동 초점을 안정적으로 단계 이동하지 못함
- 카메라의 초점 범위를 자동으로 판정할 수 없으면 `FOCUS_STACK_FOCUS_MIN`과 `FOCUS_STACK_FOCUS_MAX`를 직접 설정해야 할 수 있음
- 촬영할 때는 피사체와 카메라를 최대한 고정할 것
- Android의 결과 품질도 촬영 중 피사체가 얼마나 안정적인지에 달려 있음. 이동, 배율 변화, 브리딩, 국부 잔차는 보정할 수 있지만 촬영 중 움직였거나 가려진 내용은 되살릴 수 없음
