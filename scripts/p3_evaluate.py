# scripts/p3_evaluate.py
# 학습된 모델(checkpoints/best_mlp.pth)을 평가하는 코드 (교수님 p2·p3는 그대로 두고 새로 만든 파일)
#
#   1) 검증 데이터(data/dataset/X_val, y_val) : 30프레임 구간 단위 혼동 행렬, precision / recall / F1
#   2) 테스트 영상(data/test_keypoints/<class>/*.npz) : 구간 단위 + 영상 단위(구간 확률 평균, p4와 같은 방식)
#
# 실행: python scripts/p3_evaluate.py              (베이스라인 MLP)
#       python scripts/p3_evaluate.py --model lstm  (LSTM)
#       데이터셋을 p2_create_dataset_v2.py --normalize 로 만들었다면 여기에도 --normalize 추가
#       (테스트 영상에도 같은 각도 표준화를 적용해야 함)
#       python scripts/p3_evaluate.py --model lstm --test-dir data/test_keypoints_v2  (실험 E·F)
# 결과: 터미널 출력 + results/ 폴더에 혼동 행렬 그림(png)과 지표(json), 파일 이름 앞에 모델 이름

import sys
import json
import argparse
from pathlib import Path
from importlib import import_module

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

p2 = import_module("p2_create_dataset")          # 교수님 코드의 함수를 그대로 사용

DATA_DIR = ROOT / "data" / "dataset"
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results"


def predict(model, X, device):
    """X: (N, 30, 99) → 클래스별 확률 (N, C)"""
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32, device=device))
        return torch.softmax(logits, dim=1).cpu().numpy()


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)          # 행 = 정답, 열 = 예측
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def metrics_from_cm(cm, names):
    rows = []
    for i, name in enumerate(names):
        tp = cm[i, i]
        pred_total = cm[:, i].sum()           # 모델이 이 클래스라고 답한 개수
        true_total = cm[i, :].sum()           # 실제 이 클래스인 개수
        precision = tp / pred_total if pred_total else 0.0
        recall = tp / true_total if true_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class": name, "n": int(true_total),
                     "precision": precision, "recall": recall, "f1": f1})
    present = [r for r in rows if r["n"] > 0]
    summary = {
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0,
        "macro_f1": float(np.mean([r["f1"] for r in present])) if present else 0.0,
    }
    return rows, summary


def report(title, cm, names, tag):
    rows, summary = metrics_from_cm(cm, names)
    w = max(len(n) for n in names) + 2

    print(f"\n===== {title} =====")
    print("혼동 행렬 (행 = 정답, 열 = 예측)")
    print(" " * w + "".join(f"{n[:10]:>12}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:<{w}}" + "".join(f"{v:>12d}" for v in cm[i]))

    print(f"\n{'class':<{w}}{'n':>6}{'precision':>11}{'recall':>9}{'F1':>8}")
    for r in rows:
        print(f"{r['class']:<{w}}{r['n']:>6}{r['precision']:>11.3f}{r['recall']:>9.3f}{r['f1']:>8.3f}")
    print(f"\nAccuracy {summary['accuracy']:.3f} | Macro F1 {summary['macro_f1']:.3f}")

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_class": rows, "confusion": cm.tolist(),
                   "labels": names}, f, indent=2, ensure_ascii=False)
    save_cm_figure(cm, names, title, RESULT_DIR / f"confusion_{tag}.png")


def save_cm_figure(cm, names, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.3 * n + 2, 1.2 * n + 1.5))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)   # 행 기준 비율로 색칠
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(n), names, rotation=30, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"그림 저장 → {path.relative_to(ROOT)}")


def load_model(kind, n, device):
    if kind == "lstm":
        model = import_module("p3_train_lstm").ActionLSTM(num_classes=n)
    else:
        model = import_module("p3_train_mlp").ActionMLP(num_classes=n)
    path = ROOT / "checkpoints" / f"best_{kind}.pth"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "lstm"], default="mlp")
    parser.add_argument("--normalize", action="store_true", help="테스트 영상에 각도 표준화 적용")
    parser.add_argument("--test-dir", default="data/test_keypoints", help="테스트 키포인트 폴더 (실험 E·F: data/test_keypoints_v2)")
    args = parser.parse_args()
    TEST_DIR = ROOT / args.test_dir
    kind = args.model
    norm = import_module("p2_create_dataset_v2").normalize_facing if args.normalize else None
    print(f"Model: {kind} | 각도 표준화: {'ON' if norm else 'OFF'} | 테스트: {args.test_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    n = len(names)

    model = load_model(kind, n, device)

    # 1) 검증 데이터
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    pred = predict(model, X_val, device).argmax(1)
    report(f"[{kind}] Validation (30-frame windows)", confusion(y_val, pred, n), names, f"{kind}_val")

    # 2) 테스트 영상
    if not TEST_DIR.exists():
        print(f"\n(테스트 폴더 없음: {TEST_DIR.relative_to(ROOT)} → 검증 결과만 출력)")
        return

    win_true, win_pred, vid_true, vid_pred, details = [], [], [], [], []
    for cls_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        if cls_dir.name not in labels:
            print(f"⚠️  학습에 없는 클래스 폴더: {cls_dir.name} → 건너뜀")
            continue
        label = labels[cls_dir.name]
        for path in sorted(cls_dir.glob("*.npz")):
            motion = p2.load_raw_keypoints(path)
            if norm:
                motion, _ = norm(motion)
            seqs = p2.create_sequences(motion)
            if not seqs:
                print(f"⚠️  너무 짧음(30프레임 미만): {path.name}")
                continue
            prob = predict(model, np.asarray(seqs, dtype=np.float32), device)
            win_pred += prob.argmax(1).tolist()
            win_true += [label] * len(prob)
            video_label = int(prob.mean(0).argmax())
            vid_true.append(label)
            vid_pred.append(video_label)
            details.append((cls_dir.name, path.name, names[video_label], float(prob.mean(0).max())))

    if not vid_true:
        print("\n(테스트 영상 없음 → 검증 결과만 출력)")
        return

    report(f"[{kind}] Test (30-frame windows)", confusion(win_true, win_pred, n), names, f"{kind}_test_window")
    report(f"[{kind}] Test (per video)", confusion(vid_true, vid_pred, n), names, f"{kind}_test_video")

    print("\n영상별 예측")
    for true_name, file, pred_name, conf in details:
        mark = "✅" if true_name == pred_name else "❌"
        print(f"{mark} {true_name:<14} → {pred_name:<14} ({conf:.2f})  {file}")


if __name__ == "__main__":
    main()
