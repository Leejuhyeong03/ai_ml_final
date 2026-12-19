# scripts/p4_demo.py
# 데모 영상 만들기: 테스트 영상(학습에 안 쓴 세션 B)에 모델 예측을 겹쳐 그려서 MP4 하나로 저장
#
#   - 왼쪽: 원본 영상 + 관절 뼈대
#   - 오른쪽: 정답, 현재 30프레임 구간의 예측과 확률 막대, 지금까지의 영상 판정
#   - 예측이 정답과 다르면 빨간 테두리 + "WRONG" 표시 (실패 장면)
#   - 맨 앞 소개 화면, 영상마다 제목 화면, 맨 끝 결과 요약 화면
#
# 실행: python scripts/p4_demo.py
#       python scripts/p4_demo.py --speed 1.5          (1.5배속, 데모 길이 줄일 때)
#       python scripts/p4_demo.py --max-sec 30         (영상마다 앞 30초만)
#       python scripts/p4_demo.py --rotate cw          (화면만 시계방향 90도 회전, 예측은 그대로)
# 기본 모델: results/exp_C/seed_42/best_lstm.pth (최종 모델 = 실험 C, LSTM)
# 결과: demo/demo.mp4, demo/demo_results.json

import sys
import json
import argparse
from pathlib import Path
from importlib import import_module

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

p2 = import_module("p2_create_dataset_v2")      # create_sequences (30프레임, 간격 15) 그대로 사용

TEST_VIDEO_DIR = ROOT / "data" / "my_videos" / "test"
LABELS_PATH = ROOT / "data" / "dataset" / "labels.json"
DEFAULT_CKPTS = [ROOT / "results" / "exp_C" / "seed_42" / "best_lstm.pth",
                 ROOT / "checkpoints" / "best_lstm.pth"]
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi")

SEQ, STRIDE = p2.SEQ_LENGTH, p2.STRIDE

# 화면 배치 (1280 x 720, 왼쪽 영상 / 오른쪽 정보 패널)
W, H = 1280, 720
VID_W = 840
OUT_FPS = 30

# 색 (BGR)
WHITE, GRAY, DARK = (255, 255, 255), (170, 170, 170), (32, 32, 32)
GREEN, RED, YELLOW, BLUE = (80, 200, 80), (60, 60, 230), (0, 210, 255), (184, 108, 0)

# BlazePose 뼈대 연결 (얼굴 제외)
CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
               (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31),
               (28, 30), (30, 32), (27, 31), (28, 32), (15, 17), (16, 18)]


# ------------------------------------------------------------------ 1. 키포인트 추출
def extract(video_path, progress=None):
    """
    프레임마다 MediaPipe 실행 (p1_extract_my_videos.py와 같은 설정)
    반환: world  (검출된 프레임 수, 33, 3)  ← 모델 입력, y 반전
          image  {프레임 번호: (33, 3) 화면 좌표 x, y, visibility}  ← 뼈대 그리기용
          det_frames [검출된 프레임 번호], n_frames, fps
    """
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                  smooth_landmarks=True, enable_segmentation=False,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    world, image, det_frames, idx = [], {}, [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            world.append([[lm.x, -lm.y, lm.z] for lm in res.pose_world_landmarks.landmark])
            image[idx] = np.array([[lm.x, lm.y, lm.visibility]
                                   for lm in res.pose_landmarks.landmark])
            det_frames.append(idx)
        idx += 1
        if progress is not None and idx % 10 == 0:
            progress(idx, total)              # 웹 페이지(web/app.py) 진행률 표시용
        if idx % 100 == 0:
            print(f"   키포인트 추출 {idx}/{total}", flush=True)
    cap.release()
    pose.close()
    return np.array(world, dtype=np.float64), image, det_frames, idx, fps


# ------------------------------------------------------------------ 2. 예측
def predict_windows(model, motion, device):
    """p3_evaluate와 같은 방식: 30프레임 구간마다 클래스 확률 (구간 수, C)"""
    seqs = p2.create_sequences(motion) if len(motion) >= SEQ else []
    if not seqs:
        return np.zeros((0, model.fc.out_features))
    with torch.no_grad():
        x = torch.tensor(np.asarray(seqs), dtype=torch.float32, device=device)
        return torch.softmax(model(x), dim=1).cpu().numpy()


def frame_states(det_frames, probs, n_frames):
    """
    프레임마다 '지금까지 끝난 마지막 구간' 번호를 계산 (실시간처럼 30프레임을 다 본 뒤에 판정)
    반환: 길이 n_frames 리스트, 값 = 구간 번호 또는 -1 (아직 30프레임이 안 모임)
    """
    state, last, pos = [-1] * n_frames, -1, {f: k for k, f in enumerate(det_frames)}
    for f in range(n_frames):
        k = pos.get(f)
        if k is not None and k >= SEQ - 1:
            w = (k - (SEQ - 1)) // STRIDE
            last = min(w, len(probs) - 1)
        state[f] = last
    return state


# ------------------------------------------------------------------ 3. 그리기
def text(img, s, org, scale=0.7, color=WHITE, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def letterbox(frame, w, h):
    fh, fw = frame.shape[:2]
    r = min(w / fw, h / fh)
    nw, nh = int(fw * r), int(fh * r)
    canvas = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh))
    return canvas, (x0, y0, nw, nh)


ROTATIONS = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
             "180": cv2.ROTATE_180}


def rotate_view(frame, lms, rotate):
    """
    화면 표시용 회전. 키포인트 추출·예측은 원본 프레임 그대로 (p1 추출과 같은 조건 유지)
    뼈대 좌표(0~1 정규화)도 같은 방향으로 돌려서 영상과 맞춤
    """
    if not rotate:
        return frame, lms
    frame = cv2.rotate(frame, ROTATIONS[rotate])
    if lms is not None:
        x, y, v = lms[:, 0], lms[:, 1], lms[:, 2]
        if rotate == "cw":
            x, y = 1 - y, x
        elif rotate == "ccw":
            x, y = y, 1 - x
        else:
            x, y = 1 - x, 1 - y
        lms = np.stack([x, y, v], axis=1)
    return frame, lms


def draw_skeleton(img, lms, box):
    x0, y0, nw, nh = box
    pts = {i: (int(x0 + x * nw), int(y0 + y * nh)) for i, (x, y, v) in enumerate(lms) if v > 0.3}
    for a, b in CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], YELLOW, 3, cv2.LINE_AA)
    for i, p in pts.items():
        if i >= 11:
            cv2.circle(img, p, 4, WHITE, -1, cv2.LINE_AA)


def draw_panel(img, info, names):
    cv2.rectangle(img, (VID_W, 0), (W, H), DARK, -1)
    x = VID_W + 24
    text(img, "Deadlift Form Classifier", (x, 42), 0.85, WHITE, 2)
    text(img, f"Model: LSTM  |  video {info['vid_no']}", (x, 72), 0.55, GRAY, 1)
    text(img, info["file"][:34], (x, 96), 0.5, GRAY, 1)

    text(img, "Ground truth", (x, 140), 0.55, GRAY, 1)
    text(img, info["true"] or "(unknown)", (x, 172), 0.9, WHITE, 2)

    w = info["window"]
    if w < 0:
        text(img, "Collecting 30 frames...", (x, 230), 0.7, YELLOW, 2)
        return
    prob = info["probs"][w]
    pred = names[int(prob.argmax())]
    color = WHITE if info["true"] is None else (GREEN if pred == info["true"] else RED)
    text(img, f"Window #{w + 1}/{len(info['probs'])}  (30 frames)", (x, 220), 0.55, GRAY, 1)
    text(img, pred, (x, 258), 1.05, color, 3)

    # 확률 막대
    for i, n in enumerate(names):
        y = 290 + i * 40
        bw = int(prob[i] * 220)
        cv2.rectangle(img, (x + 130, y), (x + 350, y + 24), (70, 70, 70), -1)
        cv2.rectangle(img, (x + 130, y), (x + 130 + bw, y + 24),
                      color if n == pred else BLUE, -1)
        text(img, n[:12], (x, y + 18), 0.5, WHITE, 1)
        text(img, f"{prob[i]:.2f}", (x + 300, y + 18), 0.45, WHITE, 1)

    # 지금까지의 영상 판정 = 끝난 구간들의 확률 평균 (p3_evaluate의 영상 단위와 같은 방식)
    mean = info["probs"][:w + 1].mean(0)
    vpred = names[int(mean.argmax())]
    vcolor = WHITE if info["true"] is None else (GREEN if vpred == info["true"] else RED)
    text(img, "Video verdict so far", (x, 480), 0.55, GRAY, 1)
    text(img, f"{vpred} ({mean.max():.2f})", (x, 514), 0.85, vcolor, 2)
    if info["true"] is not None:
        hits = int(sum(names[int(p.argmax())] == info["true"] for p in info["probs"][:w + 1]))
        text(img, f"Correct windows: {hits}/{w + 1}", (x, 554), 0.6, WHITE, 1)

    if info["true"] is not None and pred != info["true"]:
        cv2.rectangle(img, (3, 3), (VID_W - 4, H - 4), RED, 6)
        text(img, "WRONG", (20, 50), 1.1, RED, 3)


def card(lines, frames, writer):
    """검은 화면에 글자만 있는 안내 화면을 frames장 기록"""
    img = np.zeros((H, W, 3), np.uint8)
    y = H // 2 - 30 * len(lines)
    for s, scale, color in lines:
        size = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
        text(img, s, ((W - size[0]) // 2, y), scale, color, 2)
        y += int(60 * scale) + 18
    for _ in range(frames):
        writer.write(img)


# ------------------------------------------------------------------ 4. 영상 하나 처리
def render_video(path, vid_no, model, names, device, writer, speed, max_sec, rotate=None):
    true = p_true_label(path.name, names)
    print(f"\n▶ {path.name}  (정답: {true})")
    motion, image, det_frames, n_frames, fps = extract(path)
    if max_sec:
        n_frames = min(n_frames, int(max_sec * fps))
        keep = [f for f in det_frames if f < n_frames]
        motion, det_frames = motion[:len(keep)], keep
    probs = predict_windows(model, motion, device)
    if len(probs) == 0:
        print("   ⚠️ 검출된 프레임이 30개 미만 → 건너뜀")
        return None
    state = frame_states(det_frames, probs, n_frames)

    mean = probs.mean(0)
    vpred = names[int(mean.argmax())]
    win_hits = int(sum(names[int(p.argmax())] == true for p in probs)) if true else None
    print(f"   구간 {len(probs)}개 | 영상 판정 {vpred} ({mean.max():.2f})"
          + (f" | 정답 구간 {win_hits}/{len(probs)}" if true else ""))

    card([(f"Test video {vid_no}", 1.2, WHITE),
          (f"Ground truth: {true or 'unknown'}", 0.9, YELLOW),
          ("Filmed on a different day - never used in training", 0.6, GRAY)],
         int(OUT_FPS * 1.5), writer)

    cap = cv2.VideoCapture(str(path))
    ratio = OUT_FPS / (fps * speed)          # 원본 1프레임당 출력 프레임 수 (배속 반영)
    info = {"vid_no": vid_no, "file": path.name, "true": true, "probs": probs}
    for f in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        copies = int((f + 1) * ratio) - int(f * ratio)
        if copies == 0:
            continue
        frame, lms = rotate_view(frame, image.get(f), rotate)
        img, box = letterbox(frame, VID_W, H)
        if lms is not None:
            draw_skeleton(img, lms, box)
        else:
            text(img, "No person detected", (20, H - 24), 0.7, YELLOW, 2)
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:, :VID_W] = img
        info["window"] = state[f]
        draw_panel(canvas, info, names)
        for _ in range(copies):
            writer.write(canvas)
    cap.release()

    return {"file": path.name, "true": true, "pred": vpred, "confidence": float(mean.max()),
            "windows": len(probs), "correct_windows": win_hits}


def p_true_label(filename, names):
    """'hyperext_me_diag_test_01.mov' → 'hyperext' (이름 규칙이 다르면 None)"""
    stem = Path(filename).stem.lower()
    cls = stem.split("_me_")[0] if "_me_" in stem else None
    return cls if cls in names else None


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="*", help="영상 경로 (기본: data/my_videos/test 전체)")
    parser.add_argument("--ckpt", help="모델 파일 (기본: results/exp_C/seed_42/best_lstm.pth)")
    parser.add_argument("--out", default=str(ROOT / "demo" / "demo.mp4"))
    parser.add_argument("--speed", type=float, default=1.0, help="재생 배속 (예: 1.5)")
    parser.add_argument("--max-sec", type=float, default=0, help="영상마다 앞부분 N초만 사용")
    parser.add_argument("--rotate", choices=["cw", "ccw", "180"],
                        help="화면만 회전 (cw = 시계방향 90도)")
    args = parser.parse_args()

    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    ckpt = Path(args.ckpt) if args.ckpt else next((p for p in DEFAULT_CKPTS if p.exists()), None)
    if ckpt is None or not ckpt.exists():
        sys.exit("❌ 모델 파일이 없음. --ckpt 로 지정하거나 run_experiments.py 를 먼저 실행")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = import_module("p3_train_lstm").ActionLSTM(num_classes=len(names))
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device).eval()
    print(f"모델: {ckpt.relative_to(ROOT) if ckpt.is_relative_to(ROOT) else ckpt}")

    videos = [Path(v) for v in args.videos] if args.videos else sorted(
        p for p in TEST_VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        sys.exit(f"❌ 영상이 없음: {TEST_VIDEO_DIR}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (W, H))

    card([("Deadlift Form Error Classification", 1.2, WHITE),
          ("MediaPipe 3D keypoints -> LSTM (30-frame windows)", 0.7, GRAY),
          (" / ".join(names), 0.65, YELLOW),
          ("Green = correct prediction   Red = wrong prediction", 0.6, GRAY)],
         OUT_FPS * 3, writer)

    results = []
    for i, v in enumerate(videos, 1):
        r = render_video(v, f"{i}/{len(videos)}", model, names, device, writer,
                         args.speed, args.max_sec, args.rotate)
        if r:
            results.append(r)

    # 요약 화면
    lines = [("Summary (per video = mean of window probabilities)", 0.8, WHITE)]
    for r in results:
        ok = r["true"] is not None and r["pred"] == r["true"]
        mark = "OK " if ok else ("X  " if r["true"] else "?  ")
        win = f"  windows {r['correct_windows']}/{r['windows']}" if r["true"] else ""
        lines.append((f"{mark} {r['true'] or '?'} -> {r['pred']} ({r['confidence']:.2f}){win}",
                      0.65, GREEN if ok else RED))
    card(lines, OUT_FPS * 5, writer)
    writer.release()

    with open(out.with_name("demo_results.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(ckpt), "videos": results}, f, indent=2, ensure_ascii=False)

    cap = cv2.VideoCapture(str(out))
    sec = cap.get(cv2.CAP_PROP_FRAME_COUNT) / OUT_FPS
    cap.release()
    print(f"\n🎬 저장 → {out}  (길이 {int(sec // 60)}분 {int(sec % 60)}초)")
    if not 60 <= sec <= 180:
        print("   ⚠️ 제출 조건은 1~3분. --speed 또는 --max-sec 로 길이 조절")
    for r in results:
        mark = "✅" if r["true"] and r["pred"] == r["true"] else "❌"
        print(f"   {mark} {r['true']} → {r['pred']} ({r['confidence']:.2f})  {r['file']}")


if __name__ == "__main__":
    main()
