# scripts/run_experiments.py
# 실험 A~F를 시드 3개씩 자동 실행하고 결과를 실험별·시드별 폴더에 저장하는 코드
#
#   A: p2_create_dataset_v2 (분할 규칙 고정)              → 베이스라인 MLP
#   B: p2_create_dataset_v2 --normalize (+ 각도 표준화)    → 베이스라인 MLP
#   C: p2_create_dataset_v2 (분할 규칙 고정)              → LSTM
#   D: p2_create_dataset_v2 (분할 규칙 고정)              → LSTM + 학습 데이터 증강 (실험 4)
#   E: 직접 촬영 영상을 바로 세워 다시 추출한 키포인트(_v2) → LSTM (실험 5)
#   F: E + 바라보는 방향 증강(±180°, 좌우 반전)            → LSTM (실험 6)
#   각 실험을 시드 42, 7, 123으로 3번 → 평균 ± 표준편차
#
# 실행: python scripts/run_experiments.py            (전체)
#       python scripts/run_experiments.py --only D   (D만 실행, 이전 A·B·C 결과는 요약표에 그대로 유지)
#       python scripts/run_experiments.py --only E F (실험 5·6만 실행)
# 결과
#   results/exp_A/seed_42/ ... : 실행 로그(log.txt), 혼동 행렬 그림, 지표(json)
#   results/exp_A/split.json   : 검증 분할 기록
#   results/experiments_runs.csv     : 시드별 결과 (한 줄 = 한 번 실행)
#   results/experiments_summary.csv  : 실험별 평균 ± 표준편차

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"

EXPERIMENTS = [
    # (이름, 설명, 각도 표준화, 모델, 학습 추가 옵션, 학습 키포인트 폴더, 테스트 키포인트 폴더)
    ("A", "분할 규칙 고정 + MLP", False, "mlp", [], "data/raw_keypoints", "data/test_keypoints"),
    ("B", "분할 규칙 고정 + 각도 표준화 + MLP", True, "mlp", [], "data/raw_keypoints", "data/test_keypoints"),
    ("C", "분할 규칙 고정 + LSTM", False, "lstm", [], "data/raw_keypoints", "data/test_keypoints"),
    ("D", "분할 규칙 고정 + LSTM + 증강", False, "lstm", ["--augment"], "data/raw_keypoints", "data/test_keypoints"),
    ("E", "바로 세워 다시 추출 + LSTM", False, "lstm", [], "data/raw_keypoints_v2", "data/test_keypoints_v2"),
    ("F", "바로 세워 다시 추출 + LSTM + 방향 증강", False, "lstm", ["--augment-facing"],
     "data/raw_keypoints_v2", "data/test_keypoints_v2"),
]
SEEDS = [42, 7, 123]

METRICS = [  # (요약표 이름, 지표 파일 꼬리, json 키)
    ("val_acc", "val", "accuracy"), ("val_F1", "val", "macro_f1"),
    ("test_window_acc", "test_window", "accuracy"), ("test_window_F1", "test_window", "macro_f1"),
    ("test_video_acc", "test_video", "accuracy"), ("test_video_F1", "test_video", "macro_f1"),
]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def run(cmd, log):
    """스크립트를 실행하고 출력을 화면과 로그 파일에 동시에 기록"""
    line = f"\n$ python {' '.join(cmd)}\n"
    print(line, end="")
    log.write(line)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, str(SCRIPTS / cmd[0])] + cmd[1:],
                          cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    out = proc.stdout + proc.stderr
    print(out, end="")
    log.write(out)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} 실행 실패 (위 에러 메시지 확인)")
    return out


def read_metric(folder, model, tail, key):
    path = folder / f"metrics_{model}_{tail}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return round(json.load(f)["summary"][key], 4)


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return ""
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", help="실행할 실험 이름 (예: --only D)")
    only = parser.parse_args().only
    todo = [e for e in EXPERIMENTS if not only or e[0] in only]

    RESULTS.mkdir(exist_ok=True)
    runs = []
    runs_csv = RESULTS / "experiments_runs.csv"
    if only and runs_csv.exists():           # 이전 결과 중 다시 돌리지 않는 실험은 유지
        with open(runs_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["실험"] not in only:
                    row = {k: (float(v) if v not in ("", None) and k not in ("실험", "설명") else (v or None))
                           for k, v in r.items()}
                    row["seed"] = int(row["seed"])
                    runs.append(row)

    for name, desc, normalize, model, extra, data_dir, test_dir in todo:
        exp_dir = RESULTS / f"exp_{name}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 60}\n실험 {name}: {desc}\n{'=' * 60}")
        norm = ["--normalize"] if normalize else []

        with open(exp_dir / "log_dataset.txt", "w", encoding="utf-8") as log:
            run(["p2_create_dataset_v2.py", "--input", data_dir] + norm, log)
        shutil.copy(ROOT / "data" / "dataset" / "split.json", exp_dir / "split.json")

        for seed in SEEDS:
            seed_dir = exp_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            train = "p3_train_mlp_seed.py" if model == "mlp" else "p3_train_lstm.py"

            with open(seed_dir / "log.txt", "w", encoding="utf-8") as log:
                train_out = run([train, "--seed", str(seed)] + extra, log)
                run(["p3_evaluate.py", "--model", model, "--test-dir", test_dir] + norm, log)

            # 평가 결과를 시드 폴더로 이동 (다음 실행이 덮어쓰지 않게)
            for f in RESULTS.glob(f"*_{model}_*"):
                if f.is_file() and f.suffix in (".png", ".json"):
                    shutil.move(str(f), seed_dir / f.name)
            ckpt = ROOT / "checkpoints" / f"best_{model}.pth"
            if ckpt.exists():
                shutil.copy(ckpt, seed_dir / ckpt.name)

            m = re.search(r"Best validation accuracy:\s*([\d.]+)", train_out)
            row = {"실험": name, "설명": desc, "seed": seed,
                   "best_val_acc(학습중)": float(m.group(1)) if m else None}
            for col, tail, key in METRICS:
                row[col] = read_metric(seed_dir, model, tail, key)
            runs.append(row)

    runs.sort(key=lambda r: (r["실험"], int(r["seed"])))
    with open(runs_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)

    summary = []
    for name, desc, *_ in EXPERIMENTS:
        rows = [r for r in runs if r["실험"] == name]
        if not rows:
            continue
        s = {"실험": name, "설명": desc}
        for col, _, _ in METRICS:
            s[col] = mean_std([r[col] for r in rows])
        summary.append(s)
    with open(RESULTS / "experiments_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'=' * 60}\n실험 요약 (시드 {len(SEEDS)}개 평균 ± 표준편차)\n{'=' * 60}")
    for s in summary:
        print(f"\n[{s['실험']}] {s['설명']}")
        print(f"  검증  Acc {s['val_acc']} | F1 {s['val_F1']}")
        print(f"  테스트(구간) Acc {s['test_window_acc']} | F1 {s['test_window_F1']}")
        print(f"  테스트(영상) Acc {s['test_video_acc']} | F1 {s['test_video_F1']}")
    print(f"\n저장 → results/experiments_summary.csv, results/experiments_runs.csv")


if __name__ == "__main__":
    main()
