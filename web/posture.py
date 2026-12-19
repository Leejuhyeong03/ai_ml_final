"""
web/posture.py — 키포인트로 직접 잴 수 있는 자세 수치 (웹 결과 화면의 '자세 평가'용)

모델(LSTM) 판정과 별개인 '참고 수치'다. 모든 수치는 관절끼리의 각도로 계산해서
카메라 방향 · 영상 회전 · y축 반전과 상관없이 같은 값이 나온다.

  - 팔꿈치 각도   : 어깨-팔꿈치-손목 (180° = 완전히 폄)        → elbows_bent 참고
  - 락아웃 몸통 기울기: 다 일어선 순간, 다리선(발목→골반) 대비 몸통(골반→어깨)
                     + = 앞으로 숙임, − = 뒤로 젖힘                → hyperext 참고
  - 반복 횟수 (추정): 골반 각도가 펴졌다 굽는 횟수
  - 등 말림은 BlazePose 33관절에 척추 중간 점이 없어 직접 잴 수 없음 → 모델 판정만 사용
"""
import numpy as np

SH, EL, WR = (11, 12), (13, 14), (15, 16)
HIP, KNEE, ANK = (23, 24), (25, 26), (27, 28)
HEEL, TOE = (29, 30), (31, 32)


def _angle(a, b, c):
    """b에서 잰 a-b-c 각도 (도), 프레임별"""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _mid(m, pair):
    return (m[:, pair[0]] + m[:, pair[1]]) / 2


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def frame_measures(motion):
    """motion: (T, 33, 3) → 프레임별 팔꿈치 각도, 골반 각도, 몸통 기울기(부호)"""
    m = np.asarray(motion, dtype=np.float64)
    elbow = np.mean([_angle(m[:, SH[i]], m[:, EL[i]], m[:, WR[i]]) for i in range(2)], axis=0)
    hip = np.mean([_angle(m[:, SH[i]], m[:, HIP[i]], m[:, KNEE[i]]) for i in range(2)], axis=0)
    S, H, A = _mid(m, SH), _mid(m, HIP), _mid(m, ANK)
    up = _unit(H - A)                                   # 다리선 방향 (발목 → 골반)
    fwd = _mid(m, TOE) - _mid(m, HEEL)                  # 발끝 방향 = 앞
    fwd = _unit(fwd - (fwd * up).sum(-1, keepdims=True) * up)
    t = S - H                                           # 몸통 (골반 → 어깨)
    lean = np.degrees(np.arctan2((t * fwd).sum(-1), (t * up).sum(-1)))
    return elbow, hip, lean


def count_reps(hip):
    """골반 각도 히스테리시스로 '펴짐 → 굽음' 횟수 추정"""
    if len(hip) < 10:
        return 0
    hi = np.percentile(hip, 85) - 8
    lo = (np.percentile(hip, 15) + hi) / 2
    if hi - lo < 15:                                    # 움직임이 거의 없음
        return 0
    reps, up = 0, hip[0] >= hi
    for h in hip:
        if not up and h >= hi:
            up, reps = True, reps + 1
        elif up and h <= lo:
            up = False
    return reps


def judge(value, good, warn, higher_is_better=True):
    """good/warn 경계로 ok / warn / bad"""
    if higher_is_better:
        return "ok" if value >= good else ("warn" if value >= warn else "bad")
    return "ok" if value <= good else ("warn" if value <= warn else "bad")


def analyze(motion, frames=None):
    """
    기준값은 학습·검증·테스트 영상 34개의 분포를 보고 정한 경험값 (검증된 임계값 아님)
      - 팔꿈치: correct 146~171°, elbows_bent 직접 촬영 106~135° → 150° / 130°
      - 락아웃 기울기: hyperext −5~−11°, correct −11~+5° (겹침) → 참고값으로만 사용
    """
    elbow, hip, lean = frame_measures(motion)
    top = hip >= np.percentile(hip, 85)                 # 가장 펴진 15% 프레임 = 락아웃
    elbow_v = float(np.percentile(elbow, 25))           # 굽은 쪽 25% 지점
    lock_v = float(np.median(lean[top]))

    if lock_v < 0:
        lock_state = judge(-lock_v, 6, 10, higher_is_better=False)
        lock_note = "뒤로 젖힘" if lock_v < -6 else "거의 일직선"
    else:
        lock_state = judge(lock_v, 10, 20, higher_is_better=False)
        lock_note = "앞으로 기운 채 끝남" if lock_v > 10 else "거의 일직선"
    frames = list(range(len(elbow))) if frames is None else [int(f) for f in frames]
    return {
        "metrics": [
            {"key": "elbow", "name": "팔꿈치 각도", "value": round(elbow_v, 1), "unit": "°",
             "rule": "150° 이상 = 팔을 편 채 당김", "state": judge(elbow_v, 150, 130),
             "note": "팔을 편 상태" if elbow_v >= 150 else "팔꿈치가 굽음", "related": "elbows_bent"},
            {"key": "lockout", "name": "락아웃 몸통 기울기", "value": round(lock_v, 1), "unit": "°",
             "rule": "−6° ~ +10° = 다리와 일직선 (− = 뒤로 젖힘)", "state": lock_state,
             "note": lock_note, "related": "hyperext"},
        ],
        "reps": count_reps(hip),
        "series": {   # 그래프용 (사람이 검출된 프레임별)
            "frame": frames,
            "elbow": [round(float(x), 1) for x in elbow],
            "lean": [round(float(x), 1) for x in lean],
            "lockout": [bool(x) for x in top],
        },
    }
