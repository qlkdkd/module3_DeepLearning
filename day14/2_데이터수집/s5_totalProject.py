import csv
import os
import time
from collections import Counter
import cv2

TARGET, INTERVAL = 50, 0.5                     # 목표 장수, 검사 간격(초)
root = "auto_raw"
os.makedirs(root, exist_ok=True)
log = open(os.path.join(root, "meta.csv"), "a", newline="", encoding="utf-8")
writer = csv.writer(log)

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

saved, skipped = 0, Counter()                  # 저장 수, 이유별 건너뛴 수
last_small, last_check, reason = None, 0.0, "" # 마지막 저장 사진(작게), 마지막 검사 시각, 마지막 건너뛴 이유
while saved < TARGET:                          # 목표에 도달할 때까지
    ok, frame = cap.read()
    if not ok:
        break
    now = time.time()
    if now - last_check >= INTERVAL:           # 0.5초가 지났을 때만 검사
        last_check = now
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()       # 선명도
        bright = gray.mean()                                # 평균 밝기
        blown = (gray >= 250).mean()                        # 하얗게 날아간 픽셀 비율
        small = cv2.resize(gray, (160, 120))                # 비교용 작은 사진
        diff = 999.0 if last_small is None else float(cv2.absdiff(small, last_small).mean())   # 마지막 저장 사진과의 차이
        if sharp < 50:                         # 조건을 하나씩 확인해 이유를 정한다
            reason = "blurry"
        elif bright < 40:
            reason = "dark"
        elif blown > 0.2:
            reason = "overexposed"
        elif diff < 3:
            reason = "similar"
        else:                                  # 모든 조건 통과: 저장
            reason = ""
            name = time.strftime("%Y%m%d_%H%M%S") + f"_{saved:05d}.jpg"
            if cv2.imwrite(os.path.join(root, name), frame):
                writer.writerow([name, round(sharp, 1), round(bright, 1), round(min(diff, 255), 1)])
                saved += 1
                last_small = small             # 비교 기준을 방금 저장한 사진으로
        if reason:
            skipped[reason] += 1               # 이유별로 센다

    view = frame.copy()
    cv2.putText(view, f"saved {saved}/{TARGET}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if reason:
        cv2.putText(view, f"skip: {reason}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("auto collector", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

log.close()
print("저장:", saved, "장, 건너뛴 이유:", dict(skipped))
cap.release()
cv2.destroyAllWindows()
