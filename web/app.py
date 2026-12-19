# web/app.py
# 영상을 올리면 데드리프트 자세를 평가해 주는 로컬 웹 페이지 (선택 기능, 제출 필수 아님)
#
# 설치: pip install flask
# 실행: python web/app.py   →  브라우저에서 http://localhost:5000
#
# 처리 과정은 p4_demo.py와 똑같음
#   1) MediaPipe로 프레임마다 3D 키포인트 추출
#   2) 30프레임 구간(간격 15)으로 자르기
#   3) 최종 모델(LSTM, 실험 C)로 구간마다 클래스 확률 계산
#   4) 구간 확률 평균 = 영상 판정
# 올린 영상은 web/uploads/ 에 저장됨 (GitHub에 올리지 말 것)

import sys
import json
import uuid
import threading
from pathlib import Path
from importlib import import_module

import numpy as np
import torch
from flask import Flask, request, jsonify, send_file, render_template

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

demo = import_module("p4_demo")                  # extract, predict_windows 재사용
sys.path.insert(0, str(Path(__file__).resolve().parent))
import posture                                   # 자세 수치 (팔꿈치 각도, 락아웃 몸통 기울기)

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 모델 (서버 시작 때 한 번만)
with open(demo.LABELS_PATH, encoding="utf-8") as f:
    LABELS = json.load(f)
NAMES = [k for k, _ in sorted(LABELS.items(), key=lambda kv: kv[1])]
CKPT = next((p for p in demo.DEFAULT_CKPTS if p.exists()), None)
if CKPT is None:
    sys.exit("❌ 모델 파일이 없음 (results/exp_C/seed_42/best_lstm.pth)")
DEVICE = torch.device("cpu")
MODEL = import_module("p3_train_lstm").ActionLSTM(num_classes=len(NAMES))
MODEL.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))
MODEL.eval()
print(f"모델: {CKPT}")

app = Flask(__name__)
JOBS = {}                                        # job id → 진행 상태


def run_job(job_id, path, filename):
    job = JOBS[job_id]
    try:
        job.update(stage="extract", message="MediaPipe로 3D 키포인트 추출 중")

        def progress(i, total):
            job["percent"] = int(100 * i / total) if total else 0
            job["message"] = f"MediaPipe로 3D 키포인트 추출 중 ({i}/{total} 프레임)"

        motion, _, det_frames, n_frames, fps = demo.extract(path, progress)
        job.update(percent=100)

        if len(motion) < demo.SEQ:
            raise ValueError(f"사람이 검출된 프레임이 {len(motion)}개뿐 (30개 이상 필요)")

        job.update(stage="predict", message=f"30프레임 구간으로 나눠 LSTM 예측 중")
        probs = demo.predict_windows(MODEL, motion, DEVICE)

        mean = probs.mean(0)
        true = demo.p_true_label(filename, NAMES)
        windows = [{
            "start": det_frames[k * demo.STRIDE],                    # 원본 영상 프레임 번호
            "end": det_frames[k * demo.STRIDE + demo.SEQ - 1],
            "pred": int(p.argmax()),
            "probs": [round(float(x), 4) for x in p],
        } for k, p in enumerate(probs)]

        job.update(stage="done", message="완료", result={
            "names": NAMES,
            "fps": fps,
            "frames": n_frames,
            "detected": len(det_frames),
            "windows": windows,
            "mean": [round(float(x), 4) for x in mean],
            "pred": int(mean.argmax()),
            "true": NAMES.index(true) if true else None,
            "posture": posture.analyze(motion, det_frames),
        })
    except Exception as e:
        job.update(stage="error", message=str(e))


@app.route("/")
def index():
    return render_template("index.html", names=NAMES)


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("video")
    if not file or not file.filename:
        return jsonify(error="영상 파일이 없음"), 400
    ext = Path(file.filename).suffix.lower()
    if ext not in demo.VIDEO_EXT:
        return jsonify(error=f"지원하지 않는 형식: {ext} (mp4, mov, m4v, avi)"), 400

    job_id = uuid.uuid4().hex[:8]
    path = UPLOAD_DIR / f"{job_id}{ext}"
    file.save(path)
    JOBS[job_id] = {"stage": "upload", "percent": 0, "message": "업로드 완료",
                    "file": str(path), "name": file.filename}
    threading.Thread(target=run_job, args=(job_id, path, file.filename), daemon=True).start()
    return jsonify(job=job_id)


@app.route("/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="없는 작업"), 404
    return jsonify({k: v for k, v in job.items() if k != "file"})


@app.route("/video/<job_id>")
def video(job_id):
    job = JOBS.get(job_id)
    if not job:
        return "", 404
    return send_file(job["file"], conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
