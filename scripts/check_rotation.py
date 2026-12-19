# 재추출(p1_extract_my_videos_v2.py) 회전 기록 확인용
import json
from pathlib import Path

log_path = Path(__file__).resolve().parent.parent / "data" / "rotation_log.json"
log = json.load(open(log_path, encoding="utf-8"))
for name, v in log.items():
    warn = "  ⚠️" if abs(v["leg_angle"]) > 30 else ""
    print(f"{name:45s} 회전 {v['rotation']:5s} 다리 {v['leg_angle']:+5.0f}°  검출 {v['detected']}/{v['frames']}{warn}")
print(f"\n총 {len(log)}개")
