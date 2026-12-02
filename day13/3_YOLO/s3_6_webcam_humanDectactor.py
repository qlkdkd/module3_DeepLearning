import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                     # 검출 모델

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

cv2.namedWindow("stable")                      # 트랙바를 붙일 창
cv2.createTrackbar("N frames", "stable", 5, 30, lambda v: None)   # 연속 몇 장이면 바꿀지
raw_hist, stable_hist = [], []                 # 프레임마다 원래 판정과 안정된 판정 (True/False)
stable, streak = False, 0                      # 안정된 판정, 지금 판정과 다른 값이 연속으로 나온 수
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    n = max(cv2.getTrackbarPos("N frames", "stable"), 1)   # 연속 장수 기준 (최소 1)
    r = model(frame, classes=[0], conf=0.5, verbose=False)[0]   # 사람만 찾는다
    raw = len(r.boxes) > 0                     # 원래 판정: 이번 화면에 사람이 있나
    streak = streak + 1 if raw != stable else 0   # 안정된 값과 다르면 연속 수를 센다
    if streak >= n:                            # N장 연속으로 다르면
        stable, streak = raw, 0                # 그때서야 안정된 판정을 바꾼다
    raw_hist.append(raw)
    stable_hist.append(stable)
    for row, hist in ((400, raw_hist), (440, stable_hist)):   # 위 띠: 원래, 아래 띠: 안정
        for i, v in enumerate(hist[-120:]):    # 최근 120장
            cv2.rectangle(frame, (20 + 5 * i, row), (24 + 5 * i, row + 30), (0, 200, 0) if v else (90, 90, 90), -1)   # 한 장 = 5픽셀 칸
    cv2.putText(frame, f"raw {raw}  stable {stable}  N {n}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)   # 지금 판정
    cv2.imshow("stable", frame)                # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

flips = lambda h: sum(a != b for a, b in zip(h, h[1:]))   # 값이 바뀐 횟수를 세는 함수
print(f"{len(raw_hist)}장 중 원래 판정 바뀜 {flips(raw_hist)}번, 안정된 판정 바뀜 {flips(stable_hist)}번")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
