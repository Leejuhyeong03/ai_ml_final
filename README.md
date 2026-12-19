<img width="669" height="462" alt="image" src="https://github.com/user-attachments/assets/ba66cbeb-adae-4269-88e9-6ebc642b5317" /><img width="670" height="632" alt="image" src="https://github.com/user-attachments/assets/6b72e845-f251-4036-8921-68024d3be4cf" /># Deadlift Form Classifier

MediaPipe BlazePose 3D 키포인트로 데드리프트 자세 오류 4가지를 분류하는 프로젝트
중앙대학교 인공지능과머신러닝 기말 프로젝트 · 이주형 (20231186)

| 클래스 | 뜻 |
|---|---|
| `correct` | 올바른 자세 |
| `rounded_back` | 들어 올릴 때 허리·등이 둥글게 말림 |
| `elbows_bent` | 팔꿈치를 굽힌 채 팔로 당김 |
| `hyperext` | 다 일어선 뒤 상체를 뒤로 과하게 젖힘 |

## 1. 환경과 설치
- Python 3.9 (Anaconda 권장)
```
conda create -n deadlift python=3.9
conda activate deadlift
pip install -r requirements.txt
```
- 모든 명령은 레포 최상위 폴더에서 실행합니다.
- `data/dataset/labels.json`(클래스 번호)은 레포에 포함되어 있어, 학습 없이도 예측·데모를 실행할 수 있습니다.

## 2. 학습 (실험 재현)
```
python scripts/run_experiments.py
```
실험 1~6을 시드 3개(42, 7, 123)로 실행합니다. 실험마다 아래 순서로 진행됩니다.

1. `p2_create_dataset_v2.py`: 키포인트 → 30프레임 구간(stride 15), 영상 단위 분할 → `data/dataset/`
2. 학습: `p3_train_mlp_seed.py`(교수님 MLP, 시드만 변경) 또는 `p3_train_lstm.py`
3. `p3_evaluate.py`: 검증·테스트 혼동 행렬, precision / recall / F1, 영상 단위 정확도

| 실험 | 내용 | 명령에 붙는 옵션 |
|---|---|---|
| A (1) | 분할 규칙 고정 + MLP (베이스라인) | |
| B (2) | + 각도 표준화 | `p2 --normalize` |
| C (3) | LSTM **← 최종 모델** | `p3_train_lstm.py` |
| D (4) | LSTM + 학습 중 증강 | `p3_train_lstm.py --augment` |
| E (5) | 직접 촬영 영상을 바로 세워 다시 추출한 키포인트 + LSTM | `p2 --input data/raw_keypoints_v2`, `p3_evaluate --test-dir data/test_keypoints_v2` |
| F (6) | E + 바라보는 방향 증강 (±180° 회전, 좌우 반전) | E와 같음 + `p3_train_lstm.py --augment-facing` |

결과는 `results/exp_X/seed_N/`(모델, 지표, 혼동 행렬)와 `results/experiments_summary.csv`에 저장됩니다.
실험 하나만 다시 돌리려면 `python scripts/run_experiments.py --only C`

실험 5·6의 키포인트(`data/raw_keypoints_v2/`, `data/test_keypoints_v2/`)는 레포에 포함되어 있습니다. 영상에서 직접 다시 만들려면 영상을 `data/my_videos/`에 넣고 `python scripts/p1_extract_my_videos_v2.py`를 실행합니다. 영상마다 4방향(0°, 시계 90°, 반시계 90°, 180°)을 시험해 사람이 서 있는 방향을 자동으로 골라 추출하고, 고른 방향은 `data/rotation_log.json`에 기록됩니다.

## 3. 예측과 데모
학습된 최종 모델 `results/exp_C/seed_42/best_lstm.pth`가 레포에 포함되어 있어 학습 없이 바로 실행할 수 있습니다.

| 명령 | 하는 일 |
|---|---|
| `python scripts/p4_predict_lstm.py` | 테스트 영상 4개 예측 + Unity용 CSV (`data/output/`) |
| `python scripts/p4_predict_lstm.py --input <npz> --view` | 영상 하나를 viser 3D로 재생 (교수님 p4_predict와 같은 방식) |
| `python scripts/p4_demo.py --rotate cw` | 원본 영상 위에 구간별 예측을 겹친 데모 영상 → `demo/demo.mp4` |
| `python web/app.py` | 영상 업로드 자세 평가 페이지 → 브라우저에서 http://127.0.0.1:5000 |

`p4_demo.py`는 원본 영상이 필요합니다. 영상은 레포에 없으므로 `data/my_videos/test/`에 직접 넣어야 합니다.

웹 페이지(`web/app.py`)는 영상을 올리면 다음을 보여 줍니다.
- 자세 판정: LSTM 영상 판정(구간 확률 평균)과 고치는 법
- 관절 각도로 잰 참고 수치 (`web/posture.py`): 팔꿈치 각도, 락아웃 몸통 기울기, 반복 횟수(추정). 관절끼리의 각도라 카메라 방향·영상 회전과 무관하며, 기준값은 이 프로젝트 영상 34개의 분포를 보고 정한 경험값입니다. 등 말림은 BlazePose에 척추 중간 점이 없어 직접 잴 수 없어 모델 판정만 사용합니다.
- 구간별 판정과 관절 각도 그래프 (영상 재생과 연동)

## 4. 결과 요약
테스트 = 학습과 다른 날 직접 촬영한 영상 4개 (클래스당 1개, 301구간). 시드 3개 평균 ± 표준편차

| 실험 | 검증 F1 | 테스트 구간 F1 | 테스트 영상 Acc |
|---|---|---|---|
| 1 MLP | 0.693 ± 0.016 | 0.388 ± 0.075 | 0.583 ± 0.289 |
| 2 MLP + 각도 표준화 | 0.536 ± 0.038 | 0.255 ± 0.018 | 0.333 ± 0.144 |
| **3 LSTM (최종)** | 0.665 ± 0.020 | **0.420 ± 0.047** | **0.750 ± 0.000** |
| 4 LSTM + 증강 | 0.636 ± 0.016 | 0.414 ± 0.043 | 0.583 ± 0.144 |
| 5 바로 세워 다시 추출 | 0.646 ± 0.039 | 0.394 ± 0.049 | 0.667 ± 0.144 |
| 6 다시 추출 + 방향 증강 | 0.423 ± 0.071 | 0.399 ± 0.057 | 0.500 ± 0.250 |

- 최종 모델은 테스트 영상 4개 중 3개를 맞힘. `correct`(측면) 영상은 최종 모델의 모든 시드에서 `rounded_back`으로 판정 (실험 1·3·4는 모든 시드에서 `rounded_back`, 실험 5는 `hyperext`. 실험 2와 실험 6 seed 42만 맞혔지만 다른 클래스를 더 많이 틀림)
- 검증(0.72)과 테스트(0.45)의 차이가 큼 → 처음 보는 날의 영상에 대한 일반화가 가장 큰 한계
- 직접 촬영 영상의 키포인트가 옆으로 누운 채 추출된 것을 발견 (휴대폰 영상의 회전 정보 누락). 바로 세워 다시 추출(실험 5)하고 방향 증강을 더해도(실험 6) 실험 3보다 나아지지 않아 최종 모델로 채택하지 않음. correct 영상의 오답이 rounded_back에서 hyperext로 바뀌었을 뿐이라, 핵심 원인은 학습용 측면 correct 영상이 1개뿐인 데이터 부족으로 판단
- 자세한 분석은 보고서 참고

## 데이터
- 원본 영상은 저작권·개인정보 때문에 올리지 않고, 추출한 키포인트(`.npz`)만 포함합니다.
  - `data/raw_keypoints/<class>/`: 학습·검증 (유튜브 + 직접 촬영)
  - `data/test_keypoints/<class>/`: 테스트 (다른 날 직접 촬영)
  - `data/raw_keypoints_v2/`, `data/test_keypoints_v2/`: 직접 촬영 영상을 바로 세워 다시 추출한 버전 (실험 5·6, 유튜브는 그대로 복사)
- 키포인트 형식: `data` = (프레임 × 33, 6) 배열, 열 = frame, landmark, x, y, z, visibility (BlazePose world 좌표, m)
- 새 영상에서 키포인트를 만들려면
  - 유튜브: `scripts/p1_create_raw_keypoints.py`의 `url_list`에 주소를 넣고 `python scripts/p1_create_raw_keypoints.py` → 만들어진 npz를 `data/raw_keypoints/<class>/`로 옮김
  - 직접 촬영: 영상 이름을 `{class}_me_{angle}_{nn}.mp4`로 `data/my_videos/train` 또는 `test`에 넣고 `python scripts/p1_extract_my_videos.py`
- 유튜브 영상 출처는 보고서 부록에 표기했습니다.

## 파일 구성
```
results/exp_C/seed_42/best_lstm.pth   최종 모델 (실험 3 LSTM, seed 42)
checkpoints/best_mlp.pth              베이스라인 MLP (교수님 p4_predict.py용)
scripts/
  p1_create_raw_keypoints.py (원본) 유튜브 영상 → 키포인트
  p1_extract_my_videos.py   직접 촬영 영상 → 키포인트
  p1_extract_my_videos_v2.py 직접 촬영 영상을 바로 세워 다시 추출 (실험 5·6)
  check_rotation.py         다시 추출할 때 고른 회전 방향 확인 (data/rotation_log.json)
  p2_create_dataset.py      (원본) 무작위 영상 분할
  p2_create_dataset_v2.py   분할 규칙 고정 (+ --normalize)
  p3_train_mlp.py           (원본, 클래스 수 한 줄만 수정)
  p3_train_mlp_seed.py      원본 MLP를 시드만 바꿔 실행
  p3_train_lstm.py          LSTM (+ --augment, --augment-facing)
  p3_evaluate.py            혼동 행렬 · F1 · 영상 단위 정확도
  run_experiments.py        실험 1~6 × 시드 3개
  p4_predict.py             (원본) 영상 예측 · Unity CSV · viser
  p4_predict_lstm.py        최종 LSTM으로 p4_predict 실행
  p4_demo.py                데모 영상 생성
web/app.py, web/templates/  업로드 자세 평가 페이지
web/posture.py              관절 각도 참고 수치 (팔꿈치 각도, 락아웃 몸통 기울기, 반복 횟수)
utils/                      (원본) viser 시각화
```
