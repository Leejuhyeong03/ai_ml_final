# scripts/p3_train_lstm.py
# 개선 모델: LSTM 분류기 (교수님 p3_train_mlp.py는 그대로 두고 새로 만든 파일)
#
# 베이스라인 MLP와 공정하게 비교하려고 아래는 p3와 전부 같게 맞춤
#   - 같은 데이터 (p2가 만든 data/dataset/X_train, X_val …)
#   - 같은 학습 설정 (batch 16, epoch 30, Adam lr 0.001, CrossEntropyLoss)
#   - 검증 정확도가 가장 높은 epoch의 모델을 저장
# 다른 점은 "모델 구조" 하나뿐 → 성능 차이를 구조 차이로 설명할 수 있음
#
# 실행
#   python scripts/p3_train_lstm.py                    (seed 42)
#   python scripts/p3_train_lstm.py --seed 7           (다른 seed로 반복 실험)
#   python scripts/p3_train_lstm.py --augment          (실험 4: 학습 데이터 증강)
#   python scripts/p3_train_lstm.py --augment-facing   (실험 F: 바라보는 방향 증강)
#
# --augment (실험 4)
#   진단: 본인 학습 영상이 클래스·각도마다 1개, 하루치뿐이라 다른 날 찍은 영상에서 성능이 크게 떨어짐
#   방법: 학습 배치마다 좌표를 무작위로 조금씩 바꿔 "촬영 조건의 미세한 차이"를 흉내 냄 (검증·테스트는 그대로)
#     1) 몸 방향 회전: 세로축(y) 기준 ±15°  → 서 있는 방향·카메라 각도 차이
#     2) 크기 조절: 0.9 ~ 1.1배            → 체형·카메라 거리 차이
#     3) 노이즈: 표준편차 1cm               → MediaPipe 추정 오차
#
# --augment-facing (실험 F)
#   진단: 측면 영상은 사람이 화면 왼쪽을 보느냐 오른쪽을 보느냐에 따라 좌표가 완전히 달라짐.
#         학습의 측면 영상은 클래스마다 1개라 한쪽 방향만 배움
#   방법: 학습 배치마다 (검증·테스트는 그대로)
#     1) 몸 방향 회전: 세로축(y) 기준 ±180° (어느 방향을 보고 서 있어도 같은 자세로)
#     2) 좌우 반전: 50% 확률로 x 부호를 바꾸고 왼쪽·오른쪽 관절 번호를 맞바꿈
#     3) 크기 0.9~1.1배, 노이즈 1cm (실험 4와 같음)

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

AUG_ROT_DEG = 15.0
AUG_SCALE = 0.10
AUG_NOISE_M = 0.01


# 좌우 반전 시 맞바꿀 관절 번호 (BlazePose 33개: 0 코, 1~3↔4~6 눈, 7↔8 귀, 9↔10 입, 11↔12 어깨 …)
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19,
          22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]


def augment_facing(X):
    """X: (B, 30, 99) → 같은 모양. 방향 ±180° 회전 + 50% 좌우 반전 + 크기·노이즈"""
    B = X.shape[0]
    P = X.view(B, X.shape[1], 33, 3)
    theta = (torch.rand(B, device=X.device) * 2 - 1) * np.pi
    c, s = torch.cos(theta)[:, None, None], torch.sin(theta)[:, None, None]
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    P = torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1)
    mirrored = P[:, :, MIRROR].clone()
    mirrored[..., 0] = -mirrored[..., 0]
    flip = (torch.rand(B, device=X.device) < 0.5)[:, None, None, None]
    P = torch.where(flip, mirrored, P)
    scale = 1 + (torch.rand(B, 1, 1, 1, device=X.device) * 2 - 1) * AUG_SCALE
    P = P * scale + torch.randn_like(P) * AUG_NOISE_M
    return P.reshape(B, X.shape[1], 99)


def augment(X):
    """X: (B, 30, 99) → 같은 모양. 샘플마다 다른 회전·크기·노이즈 적용"""
    B = X.shape[0]
    P = X.view(B, X.shape[1], 33, 3)
    theta = (torch.rand(B, device=X.device) * 2 - 1) * np.radians(AUG_ROT_DEG)
    c, s = torch.cos(theta)[:, None, None], torch.sin(theta)[:, None, None]
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    x2 = c * x + s * z                        # y축 기준 회전
    z2 = -s * x + c * z
    P = torch.stack([x2, y, z2], dim=-1)
    scale = 1 + (torch.rand(B, 1, 1, 1, device=X.device) * 2 - 1) * AUG_SCALE
    P = P * scale
    P = P + torch.randn_like(P) * AUG_NOISE_M
    return P.reshape(B, X.shape[1], 99)


class ActionLSTM(nn.Module):
    """
    입력 x: (batch, 30프레임, 99) — 99 = 관절 33개 × (x, y, z)

    MLP와의 차이
      MLP  : 30프레임을 한 줄(2970개 숫자)로 펼쳐서 한 번에 봄 → 프레임 순서 정보가 사라짐
      LSTM : 1프레임씩 순서대로 읽으면서 '기억(hidden state)'을 갱신 → 동작이 어떤 순서로 변하는지 학습
    """

    def __init__(self, input_size=99, hidden_size=64, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(0.3)          # 과적합 완화 (베이스라인에서 과적합이 관찰됨)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)                   # out: (batch, 30, hidden) — 프레임마다의 기억
        last = out[:, -1, :]                    # 30프레임을 다 읽은 뒤의 마지막 기억 = 구간 전체 요약
        return self.fc(self.dropout(last))      # → 클래스별 점수 (batch, num_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="실험 4: 학습 데이터 증강")
    parser.add_argument("--augment-facing", action="store_true", help="실험 F: 바라보는 방향 증강")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aug_name = "facing" if args.augment_facing else ("ON" if args.augment else "OFF")
    print("Device:", device, "| Seed:", args.seed, "| Augment:", aug_name)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        num_classes = len(json.load(f))
    print("Classes:", num_classes)

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = ActionLSTM(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    best_val_acc = -1.0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            if args.augment_facing:
                X = augment_facing(X)
            elif args.augment:
                X = augment(X)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                val_loss += criterion(logits, y).item() * len(y)
                val_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)
        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})

        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_DIR / "best_lstm.pth")

    log_dir = ROOT / "results"
    log_dir.mkdir(exist_ok=True)
    tag = "_facing" if args.augment_facing else ("_aug" if args.augment else "")
    with open(log_dir / f"history_lstm{tag}_seed{args.seed}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
