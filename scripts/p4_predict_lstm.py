# scripts/p4_predict_lstm.py
# 교수님 p4_predict.py를 최종 모델(LSTM)로 실행하는 파일 (교수님 원본은 수정하지 않음)
#
# 원본과 다른 점 (원본은 MLP, 입력 파일 경로가 코드에 고정)
#   - 모델: ActionLSTM, 기본 파일 results/exp_C/seed_42/best_lstm.pth (최종 모델 = 실험 C)
#   - 입력: --input 으로 지정 (기본: data/test_keypoints 안의 테스트 영상 전체)
# 나머지(키포인트 읽기, 30프레임 구간, 구간 확률 평균, Unity CSV, viser 재생)는
# 교수님 p4_predict.py의 함수를 그대로 가져다 씀
#
# 실행: python scripts/p4_predict_lstm.py                       (테스트 4개 예측 + Unity CSV)
#       python scripts/p4_predict_lstm.py --input data/test_keypoints/correct/correct_me_side_test_01.npz --view
#                                                               (한 영상 + viser 3D 재생)
# 결과: 터미널 출력 + data/output/<영상이름>_<예측>.csv (Unity용)

import sys
import json
import argparse
from pathlib import Path
from importlib import import_module

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

p4 = import_module("p4_predict")                 # 교수님 원본의 함수 재사용
ActionLSTM = import_module("p3_train_lstm").ActionLSTM

DEFAULT_CKPTS = [ROOT / "results" / "exp_C" / "seed_42" / "best_lstm.pth",
                 ROOT / "checkpoints" / "best_lstm.pth"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="*", help="npz 파일 (기본: data/test_keypoints 전체)")
    parser.add_argument("--ckpt", help="모델 파일 (기본: results/exp_C/seed_42/best_lstm.pth)")
    parser.add_argument("--view", action="store_true", help="마지막 영상을 viser 3D로 재생")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(p4.LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    ckpt = Path(args.ckpt) if args.ckpt else next((p for p in DEFAULT_CKPTS if p.exists()), None)
    if ckpt is None or not ckpt.exists():
        sys.exit("❌ 모델 파일이 없음. --ckpt 로 지정")
    model = ActionLSTM(num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    print(f"Model: LSTM ({ckpt})")

    inputs = [Path(p) for p in args.input] if args.input else \
        sorted((ROOT / "data" / "test_keypoints").glob("*/*.npz"))

    for path in inputs:
        motion = p4.load_raw_keypoints(path)
        sequences = p4.create_sequences(motion)
        with torch.no_grad():
            prob = torch.softmax(model(torch.from_numpy(sequences).to(device)), dim=1)
        avg = prob.mean(dim=0)                    # 원본과 같은 방식: 구간 확률 평균
        pred_id = avg.argmax().item()
        pred = id_to_label[pred_id]

        true = path.parent.name if path.parent.name in labels else None
        mark = "" if true is None else ("✅" if pred == true else "❌")
        print(f"\nInput: {path.name}  (정답 폴더: {true})")
        print(f"Frames: {len(motion)} | Sequences: {len(sequences)}")
        for i, p in enumerate(avg):
            print(f"  {id_to_label[i]:<14}: {p.item():.4f}")
        print(f"Predicted action: {pred} {mark}")

        p4.export_unity_csv(motion, ROOT / "data" / "output" / f"{path.stem}_{pred}.csv")

    if args.view:                                 # 원본과 같은 viser 재생 (마지막 영상)
        vis = p4.PoseViser(fps=30)
        vis.server.gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg[pred_id].item()),
                                  disabled=True)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
