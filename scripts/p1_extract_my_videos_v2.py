# scripts/p1_extract_my_videos_v2.py
# 직접 촬영 영상을 "사람이 똑바로 서 있게" 돌린 뒤 키포인트를 다시 추출하는 코드 (실험 E·F용)
#
# 왜 필요한가 (12/18 분석)
#   기존 p1_extract_my_videos.py로 추출한 직접 촬영 영상은 휴대폰 영상의 회전 정보가 무시돼
#   사람이 옆으로 누운 상태로 MediaPipe에 들어갔음.
#     - 골반 → 발목 방향: 유튜브 영상 약 0°(아래), 직접 촬영 영상 약 90°(옆)
#     - 측면 영상끼리도 12/6 학습과 12/8 테스트의 몸 방향이 반대
#   → 모델이 자세 대신 "누운 방향"을 학습. MediaPipe도 서 있는 사람에 맞춰 만들어져
#     누운 사람의 3D 추정이 부정확할 수 있음
#
# 하는 일
#   1) 영상마다 프레임 20장을 뽑아 0° / 시계 90° / 반시계 90° / 180° 네 방향으로 돌려 보고,
#      화면에서 "어깨 → 골반 → 발목"이 위에서 아래로 놓이는 방향을 자동으로 고름
#   2) 그 방향으로 모든 프레임을 돌린 뒤 키포인트 추출 (설정은 p1_extract_my_videos.py와 같음)
#   3) 결과를 새 폴더에 저장 (기존 실험 A~D의 데이터는 건드리지 않음)
#        data/my_videos/train → data/raw_keypoints_v2/<class>/
#        data/my_videos/test  → data/test_keypoints_v2/<class>/
#      유튜브 키포인트(이미 서 있음)는 data/raw_keypoints/에서 raw_keypoints_v2/로 그대로 복사
#   4) 영상마다 고른 방향과 "다리 방향(0°에 가까워야 정상)"을 출력하고 data/rotation_log.json에 저장
#
# 실행: python scripts/p1_extract_my_videos_v2.py
#       python scripts/p1_extract_my_videos_v2.py --force   (이미 있는 파일도 다시 추출)
#       python scripts/p1_extract_my_videos_v2.py --only correct_me_side_02 --rotation cw
#           (자동 선택이 틀린 영상 하나만, 회전을 직접 지정해 다시 추출)

import os
import sys
import json
import shutil
import argparse

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY_VIDEO_DIR = os.path.join(ROOT, "data", "my_videos")
OLD_TRAIN_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIRS = {
    "train": os.path.join(ROOT, "data", "raw_keypoints_v2"),
    "test": os.path.join(ROOT, "data", "test_keypoints_v2"),
}
LOG_PATH = os.path.join(ROOT, "data", "rotation_log.json")
CLASSES = ["correct", "rounded_back", "elbows_bent", "hyperext"]
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi")

ROTATIONS = {                      # 이름 → cv2.rotate 코드 (None = 그대로)
    "none": None,
    "cw": cv2.ROTATE_90_CLOCKWISE,
    "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}
N_SAMPLE = 20


def class_from_name(filename):
    """'elbows_bent_me_side_02.mp4' → 'elbows_bent' (파일 이름의 '_me_' 앞부분)"""
    stem = os.path.splitext(filename)[0].lower()
    if "_me_" not in stem:
        return None
    cls = stem.split("_me_")[0]
    return cls if cls in CLASSES else None


def rotate(frame, name):
    code = ROTATIONS[name]
    return frame if code is None else cv2.rotate(frame, code)


def upright_score(landmarks):
    """
    화면 좌표(y는 아래로 증가)에서 어깨 < 골반 < 발목 순서로 놓였는지 점수 (0~1)
    서 있거나 숙인 자세 모두 이 순서가 유지됨. 누워 있으면 순서가 깨짐
    """
    lm = landmarks.landmark
    y = lambda i, j: (lm[i].y + lm[j].y) / 2
    vis = np.mean([lm[i].visibility for i in (11, 12, 23, 24, 27, 28)])
    shoulder, hip, ankle = y(11, 12), y(23, 24), y(27, 28)
    ok = (hip - shoulder > 0.02) + (ankle - hip > 0.05)
    return ok / 2 * vis


def choose_rotation(video_path, mp_pose):
    """프레임 N_SAMPLE장으로 네 방향을 시험해 가장 '서 있는' 방향을 고름"""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), N_SAMPLE).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()

    scores = {}
    with mp_pose.Pose(static_image_mode=True, model_complexity=1,
                      min_detection_confidence=0.5) as pose:
        for name in ROTATIONS:
            s = []
            for frame in frames:
                res = pose.process(cv2.cvtColor(rotate(frame, name), cv2.COLOR_BGR2RGB))
                s.append(upright_score(res.pose_landmarks) if res.pose_landmarks else 0.0)
            scores[name] = float(np.mean(s)) if s else 0.0
    best = max(scores, key=lambda k: (scores[k], k == "none"))   # 동점이면 회전 없음 우선
    return best, scores


def extract_3d_keypoints(video_path, rot, mp_pose):
    """p1_extract_my_videos.py와 같은 설정, 프레임만 rot 방향으로 돌려서 처리"""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose_model = mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                              enable_segmentation=False, min_detection_confidence=0.5,
                              min_tracking_confidence=0.5)
    rows, frame_idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose_model.process(cv2.cvtColor(rotate(frame, rot), cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append({"frame": frame_idx, "landmark": i,
                             "x": lm.x, "y": -lm.y, "z": lm.z,      # 기존과 같이 y 반전
                             "visibility": lm.visibility})
        frame_idx += 1
        if frame_idx % 200 == 0:
            print(f"   {frame_idx}/{total}", flush=True)
    cap.release()
    pose_model.close()
    return pd.DataFrame(rows), frame_idx, fps


def leg_angle(df):
    """골반 중심 → 발목 중심 방향 (0° = 똑바로 아래). 바로 섰는지 확인용"""
    pts = df.sort_values(["frame", "landmark"])[["x", "y", "z"]].to_numpy(dtype=float).reshape(-1, 33, 3)
    d = (pts[:, 27] + pts[:, 28]) / 2 - (pts[:, 23] + pts[:, 24]) / 2
    return float(np.median(np.degrees(np.arctan2(d[:, 0], -d[:, 1]))))


def copy_youtube():
    """유튜브 키포인트는 이미 서 있으므로 raw_keypoints → raw_keypoints_v2로 그대로 복사"""
    n = 0
    for cls in CLASSES:
        src = os.path.join(OLD_TRAIN_DIR, cls)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(OUT_DIRS["train"], cls)
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(src):
            if f.endswith(".npz") and "_me_" not in f:
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                n += 1
    print(f"유튜브 키포인트 {n}개 복사 → data/raw_keypoints_v2/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="이미 있는 파일도 다시 추출")
    parser.add_argument("--only", help="이 이름(확장자 제외)의 영상만 처리")
    parser.add_argument("--rotation", choices=list(ROTATIONS), help="자동 선택 대신 회전을 직접 지정")
    args = parser.parse_args()

    import mediapipe as mp
    mp_pose = mp.solutions.pose

    if not args.only:
        copy_youtube()
    log = json.load(open(LOG_PATH, encoding="utf-8")) if os.path.exists(LOG_PATH) else {}

    for split, out_root in OUT_DIRS.items():
        in_dir = os.path.join(MY_VIDEO_DIR, split)
        if not os.path.isdir(in_dir):
            print(f"(폴더 없음: data/my_videos/{split} → 건너뜀)")
            continue
        for filename in sorted(os.listdir(in_dir)):
            if not filename.lower().endswith(VIDEO_EXT):
                continue
            cls = class_from_name(filename)
            if cls is None:
                print(f"⚠️  파일 이름에서 클래스를 못 찾음: {filename}")
                continue
            name = os.path.splitext(filename)[0]
            if args.only and name != args.only:
                continue
            out_dir = os.path.join(out_root, cls)
            out_path = os.path.join(out_dir, f"{name}.npz")
            if os.path.exists(out_path) and not (args.force or args.only):
                print(f"⏭  이미 있음: {split}/{cls}/{name}.npz")
                continue

            path = os.path.join(in_dir, filename)
            if args.rotation:
                rot, scores = args.rotation, {"manual": 1.0}
            else:
                rot, scores = choose_rotation(path, mp_pose)
            print(f"▶ [{split}] {filename} → {cls} | 회전 {rot} "
                  f"(점수 " + ", ".join(f"{k} {v:.2f}" for k, v in scores.items()) + ")", flush=True)
            df, n_frames, fps = extract_3d_keypoints(path, rot, mp_pose)
            if df.empty:
                print(f"⚠️  사람이 검출되지 않음: {filename}")
                continue

            os.makedirs(out_dir, exist_ok=True)
            np.savez(out_path, data=df.to_numpy(), fps=fps)
            detected = df["frame"].nunique()
            angle = leg_angle(df)
            warn = ""
            if detected < 0.8 * n_frames:
                warn += "  ⚠️ 검출률 낮음"
            if abs(angle) > 30:
                warn += "  ⚠️ 다리 방향이 아래가 아님, 영상 확인 필요"
            print(f"📌 저장 → {split}/{cls}/{name}.npz  (검출 {detected}/{n_frames}, "
                  f"다리 방향 {angle:+.0f}°){warn}", flush=True)
            log[f"{split}/{cls}/{name}"] = {"rotation": rot, "scores": scores,
                                            "leg_angle": angle, "detected": detected,
                                            "frames": n_frames}
            with open(LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(log, f, indent=2, ensure_ascii=False)

    print(f"\n완료. 회전 기록 → data/rotation_log.json")


if __name__ == "__main__":
    main()
