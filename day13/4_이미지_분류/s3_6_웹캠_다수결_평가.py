from collections import Counter, deque
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")                 # 분류 모델

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

N = 15                                         # 몇 장을 모아 판단할지
tops = deque(maxlen=N)                         # 최근 N장의 1등 번호
probs = deque(maxlen=N)                        # 최근 N장의 확률 전체
prev = {"single": None, "vote": None, "mean": None}   # 직전 답
changes = {"single": 0, "vote": 0, "mean": 0}  # 답이 바뀐 횟수
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    r = model(frame[90:390, 170:470], verbose=False)[0]   # 가운데 300x300 영역 분류
    p = r.probs.data.cpu().numpy()             # 1000종류 확률 전체
    tops.append(int(p.argmax()))               # 이번 장의 1등 번호를 쌓는다
    probs.append(p)                            # 이번 장의 확률을 쌓는다
    now = {"single": int(p.argmax()),                              # 한 장의 1등
           "vote": Counter(tops).most_common(1)[0][0],             # N장 다수결
           "mean": int(np.mean(probs, axis=0).argmax())}           # N장 확률 평균의 1등
    for k in now:                              # 방법마다 답이 바뀌었는지 센다
        changes[k] += prev[k] is not None and prev[k] != now[k]   # 직전과 다르면 1 더한다
    prev = now
    for i, k in enumerate(now):                # 세 줄로 답을 쓴다
        cv2.putText(frame, f"{k:6s} {r.names[now[k]]}  changes {changes[k]}", (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # 방법별 답과 바뀐 횟수
    cv2.rectangle(frame, (170, 90), (470, 390), (0, 255, 0), 2)    # 분류하는 영역
    cv2.imshow("vote vs mean", frame)          # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("답이 바뀐 횟수:", changes)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
