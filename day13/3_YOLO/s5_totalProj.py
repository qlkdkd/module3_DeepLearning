import csv
import time
from collections import deque
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                     # 모델을 불러온다
CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

prev_x, counted = {}, set()                    # ID별 이전 중심 x, 이미 센 ID
come_in, go_out, rows = 0, 0, 0                # 들어옴 수, 나감 수, 기록한 줄 수
gaps = deque(maxlen=30)                        # 최근 30장의 한 바퀴 시간
last = time.perf_counter()
f = open("count_log.csv", "w", newline="", encoding="utf-8")   # 기록 파일
writer = csv.writer(f)
writer.writerow(["time", "id", "direction"])   # 제목 줄

while True:
    ok, frame = cap.read()                     # 한 장 읽는다
    if not ok:
        break
    h, w = frame.shape[:2]
    line_x = w // 2                            # 기준선: 화면 가로 가운데
    r = model.track(frame, persist=True, conf=0.4, classes=[0], verbose=False)[0]   # 사람만 추적
    view = frame.copy()
    cv2.line(view, (line_x, 0), (line_x, h), (0, 0, 255), 2)     # 기준선을 그린다

    if r.boxes.id is not None:                 # 추적된 사람이 있으면
        ids = r.boxes.id.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), tid in zip(r.boxes.xyxy.cpu().numpy(), ids):
            cx = (x1 + x2) / 2                 # 중심 x
            if tid in prev_x and tid not in counted:   # 이전 위치가 있고 아직 안 센 ID면
                direction = None
                if prev_x[tid] < line_x <= cx: # 왼쪽에서 오른쪽으로 넘었다
                    direction = "in"
                    come_in += 1
                elif prev_x[tid] >= line_x > cx:   # 오른쪽에서 왼쪽으로 넘었다
                    direction = "out"
                    go_out += 1
                if direction:                  # 넘었으면 기록한다
                    counted.add(tid)
                    writer.writerow([time.strftime("%H:%M:%S"), int(tid), direction])
                    rows += 1
            prev_x[tid] = cx                   # 지금 위치를 기억한다
            color = (255, 0, 0) if tid in counted else (0, 255, 0)   # 센 사람은 파랑, 아니면 초록
            cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(view, f"ID {tid}", (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    now = time.perf_counter()
    gaps.append(now - last)                    # 이번 바퀴 시간(초)
    last = now
    fps = len(gaps) / sum(gaps)                # 최근 30장 평균 FPS
    cv2.putText(view, f"in {come_in}  out {go_out}  FPS {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("people counter", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

f.close()
print("들어옴:", come_in, " 나감:", go_out, " 기록한 줄 수:", rows)
cap.release()
cv2.destroyAllWindows()
