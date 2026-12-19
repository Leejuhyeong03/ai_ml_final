# scripts/p3_train_mlp_seed.py
# 교수님 p3_train_mlp.py를 "시드만 바꿔서" 실행하는 실행기 (교수님 파일은 한 글자도 고치지 않음)
#
# 교수님 코드는 main() 안에서 torch.manual_seed(42)로 시드를 고정함.
# 이 파일은 torch.manual_seed가 호출될 때 42 대신 원하는 시드가 들어가도록 바꿔치기한 뒤
# 교수님 코드를 그대로 실행함 → 모델 구조·학습 설정은 100% 동일, 시드만 다름
#
# 실행: python scripts/p3_train_mlp_seed.py --seed 7

import argparse
import runpy
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
seed = parser.parse_args().seed

_original_manual_seed = torch.manual_seed
torch.manual_seed = lambda _ignored: _original_manual_seed(seed)
print(f"Seed: {seed}")

sys.argv = [sys.argv[0]]
runpy.run_path(str(Path(__file__).resolve().parent / "p3_train_mlp.py"), run_name="__main__")
