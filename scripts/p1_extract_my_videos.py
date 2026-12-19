# scripts/p1_extract_my_videos.py
# 직접 촬영한 영상(휴대폰 파일)에서 키포인트를 뽑아 클래스 폴더에 자동 저장하는 코드
#
# 영상 넣는 곳
#   data/my_videos/train/  ← 세션 A (학습용)  → data/raw_keypoints/<class>/
#   data/my_videos/test/   ← 세션 B (테스트용) → data/test_keypoints/<class>/
#
# 파일 이름 규칙: {class}_me_{angle}_{번호}.mp4
#   예) elbows_bent_me_diag_r_01.mp4 → 클래스 elbows_bent
#       rounded_back_me_side_02.mp4 → 클래스 rounded_back
#
# 실행: python scripts/p1_extract_my_videos.py
# 이미 추출한 영상은 건너뜀

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY_VIDEO_DIR = os.path.join(ROOT, "data", "my_videos")
OUT_DIRS = {
    "train": os.path.join(ROOT, "data", "raw_keypoints"),
    "test": os.path.join(ROOT, "data", "test_keypoints"),
}
CLASSES = ["correct", "rounded_back", "elbows_bent", "hyperext"]
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi")


def class_from_name(filename):
    """'elbows_bent_me_side_02.mp4' → 'elbows_bent' (파일 이름의 '_me_' 앞부분)"""
    stem = os.path.splitext(filename)[0].lower()
    if "_me_" not in stem:
        return None
    cls = stem.split("_me_")[0]
    return cls if cls in CLASSES else None


def extract_3d_keypoints(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    pose_model = mp.solutions.pose.Pose(   # 영상마다 새로 생성
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        enable_segmentation=False, min_detection_confidence=0.5,
        min_tracking_confidence=0.5)

    rows, frame_idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append({"frame": frame_idx, "landmark": i,
                             "x": lm.x, "y": -lm.y, "z": lm.z,   # p1과 동일하게 y 반전
                             "visibility": lm.visibility})
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"   {frame_idx}/{total}", flush=True)

    cap.release()
    pose_model.close()
    return pd.DataFrame(rows), frame_idx, fps


def main():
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
                print(f"⚠️  파일 이름에서 클래스를 못 찾음: {filename} "
                      f"(예: elbows_bent_me_side_02.mp4)")
                continue

            name = os.path.splitext(filename)[0]
            out_dir = os.path.join(out_root, cls)
            out_path = os.path.join(out_dir, f"{name}.npz")
            if os.path.exists(out_path):
                print(f"⏭  이미 있음: {split}/{cls}/{name}.npz")
                continue

            print(f"▶ [{split}] {filename} → {cls}", flush=True)
            try:
                df, n_frames, fps = extract_3d_keypoints(os.path.join(in_dir, filename))
            except Exception as e:
                print(f"❌ 실패: {filename} → {e}")
                continue

            if df.empty:
                print(f"⚠️  사람이 검출되지 않음: {filename}")
                continue

            os.makedirs(out_dir, exist_ok=True)
            np.savez(out_path, data=df.to_numpy(), fps=fps)
            detected = df["frame"].nunique()
            warn = "  ⚠️ 검출률 낮음, 영상 확인 필요" if detected < 0.8 * n_frames else ""
            print(f"📌 저장 → {split}/{cls}/{name}.npz  "
                  f"(검출 {detected}/{n_frames} 프레임, {fps:.0f}fps){warn}", flush=True)


if __name__ == "__main__":
    main()