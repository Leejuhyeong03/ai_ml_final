# scripts/p2_create_dataset_v2.py
# 개선한 데이터셋 생성 코드 (교수님 p2_create_dataset.py는 그대로 두고 새로 만든 파일)
#
# 교수님 p2와 같은 점
#   - data/raw_keypoints/<class>/*.npz 를 읽음, 폴더 이름 = 라벨
#   - 30프레임(SEQ_LENGTH) 구간, 15프레임(STRIDE) 간격으로 자름
#   - 결과를 data/dataset/ 에 같은 이름으로 저장 → p3_train_mlp.py, p3_train_lstm.py 그대로 사용
#
# 바꾼 점 1) 검증 분할 규칙 고정 (교수님 p2는 영상 단위 무작위) — 모두 영상 단위 분할
#   - 본인 촬영 영상(파일 이름에 "_me_")은 학습 → 모든 클래스가 정면·대각선·측면을 다 배움
#     단, 파일 이름에 "_val"이 있는 본인 영상은 검증 (검증용으로 따로 찍은 영상, 예: _val_01, _val1)
#   - 유튜브 영상은 클래스마다 25%(최소 1개)를 검증으로 → "처음 보는 사람"에게 통하는지 확인
#   - 진짜 시험은 data/test_keypoints/ 의 세션 B 영상 (p3_evaluate.py)
#
# 바꾼 점 2) --normalize : 카메라 각도 표준화
#   MediaPipe 좌표는 카메라 기준이라 같은 자세도 정면/측면에서 숫자가 완전히 다름.
#   영상마다 몸이 바라보는 방향(골반·어깨의 좌우 방향)을 구해서, 그 방향이 항상 x축이 되도록
#   세로축(y) 기준으로 회전 → 어느 각도에서 찍어도 "몸 기준" 좌표가 됨.
#   데드리프트는 몸을 돌리지 않는 동작이라 영상 하나에 각도 하나(프레임별 각도의 평균)를 사용.
#
# 실행
#   python scripts/p2_create_dataset_v2.py              (분할 규칙만 적용, 회전 없음)
#   python scripts/p2_create_dataset_v2.py --normalize  (분할 규칙 + 각도 표준화)
#   python scripts/p2_create_dataset_v2.py --input data/raw_keypoints_v2  (실험 E·F: 바로 세워 다시 추출한 키포인트)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
YT_VAL_RATIO = 0.25
SEED = 42

L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24


def load_raw_keypoints(npz_path):
    """교수님 p2와 동일: (T, 33, 3)"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq = []
    for _, group in df.groupby("frame"):
        pts_seq.append(group.sort_values("landmark")[["x", "y", "z"]].values.astype(np.float64))
    return np.array(pts_seq)


def normalize_facing(motion):
    """
    몸의 좌우 방향(왼쪽 골반→오른쪽 골반, 왼쪽 어깨→오른쪽 어깨 평균)이
    항상 +x 를 향하도록 y축 기준 회전. 반환: (회전된 motion, 회전 각도(도))
    """
    side = (motion[:, L_HIP] - motion[:, R_HIP]) + (motion[:, L_SHOULDER] - motion[:, R_SHOULDER])
    angles = np.arctan2(side[:, 2], side[:, 0])                    # 프레임별 몸 방향 (x-z 평면)
    theta = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())  # 영상 전체 평균 방향
    c, s = np.cos(theta), np.sin(theta)
    out = motion.copy()
    x, z = motion[..., 0], motion[..., 2]
    out[..., 0] = c * x + s * z                                    # 회전 후 좌우 방향 = +x
    out[..., 2] = -s * x + c * z
    return out, float(np.degrees(theta))


def create_sequences(motion):
    """교수님 p2와 동일: (N, 30, 99)"""
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")
    return [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
            for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normalize", action="store_true", help="카메라 각도 표준화 적용")
    parser.add_argument("--input", default="data/raw_keypoints", help="키포인트 폴더 (실험 E·F: data/raw_keypoints_v2)")
    args = parser.parse_args()
    input_dir = ROOT / args.input

    rng = np.random.default_rng(SEED)
    class_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    X_train, y_train, X_val, y_val = [], [], [], []
    split_log = {"normalize": args.normalize, "input": args.input, "classes": {}}

    print(f"각도 표준화: {'ON' if args.normalize else 'OFF'} | 입력: {args.input}")

    for d in class_dirs:
        label = labels[d.name]
        paths = sorted(d.glob("*.npz"))
        mine_val = [p for p in paths if "_me_" in p.stem and "_val" in p.stem.lower()]
        mine = [p for p in paths if "_me_" in p.stem and "_val" not in p.stem.lower()]
        youtube = [p for p in paths if "_me_" not in p.stem]
        rng.shuffle(youtube)

        n_yt_val = max(1, round(len(youtube) * YT_VAL_RATIO)) if len(youtube) >= 2 else 0
        yt_val, yt_train = youtube[:n_yt_val], youtube[n_yt_val:]
        val_paths = set(yt_val) | set(mine_val)

        log = {"train": [], "val": []}
        n_tr = n_va = 0

        for path in list(mine) + list(yt_train) + list(yt_val) + list(mine_val):
            motion = load_raw_keypoints(path)
            note = ""
            if args.normalize:
                motion, deg = normalize_facing(motion)
                note = f" (회전 {deg:+.0f}°)"
            seqs = create_sequences(motion)
            if not seqs:
                print(f"  Skipped (too short): {path.name}")
                continue

            if path in val_paths:
                X_val += seqs
                y_val += [label] * len(seqs)
                n_va += len(seqs)
                log["val"].append(path.name + note)
            else:
                X_train += seqs
                y_train += [label] * len(seqs)
                n_tr += len(seqs)
                log["train"].append(path.name + note)

        split_log["classes"][d.name] = log
        print(f"\nClass: {d.name}  (본인 학습 {len(mine)}개, 본인 검증 {len(mine_val)}개, 유튜브 {len(youtube)}개)")
        print(f"  학습 구간 {n_tr}개 / 검증 구간 {n_va}개")
        for v in log["val"]:
            print(f"  검증: {v}")
        if not log["val"]:
            print("  ⚠️ 검증 영상 없음 → 이 클래스는 검증 정확도에 반영되지 않음 (_val_ 영상 추가 필요)")

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_log, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape, "| 클래스별", np.bincount(y_train, minlength=len(labels)))
    print("X_val:  ", X_val.shape, "| 클래스별", np.bincount(y_val, minlength=len(labels)))
    print("Labels: ", labels)


if __name__ == "__main__":
    main()
