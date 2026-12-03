import time
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                     # 검출 모델

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

SIZES = {ord("1"): 320, ord("2"): 640, ord("3"): 1280}   # 키별 입력 크기
size = 640                                     # 처음 크기
log = {s: {"ms": [], "boxes": []} for s in SIZES.values()}   # 크기별 기록
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    t0 = time.perf_counter()                   # 시작 시각
    r = model(frame, imgsz=size, conf=0.35, verbose=False)[0]   # 지금 크기로 검출
    ms = (time.perf_counter() - t0) * 1000     # 걸린 시간 (밀리초)
    log[size]["ms"].append(ms)                 # 시간 기록
    log[size]["boxes"].append(len(r.boxes))    # 검출 수 기록
    view = r.plot()                            # 박스가 그려진 사본
    cv2.putText(view, f"imgsz {size}  {ms:.0f} ms  boxes {len(r.boxes)}   1/2/3: 320/640/1280", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # 지금 숫자
    cv2.imshow("imgsz", view)                  # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key in SIZES:                           # 1, 2, 3 키: 크기를 바꾼다
        size = SIZES[key]
    elif key == ord("q"):                      # q 키: 끝낸다
        break

print("imgsz | 장수 | 평균 ms | 평균 검출 수")
for s, d in log.items():                       # 크기별 평균
    if d["ms"]:
        print(f"{s:5d} | {len(d['ms']):4d} | {np.mean(d['ms'][3:] or d['ms']):7.1f} | {np.mean(d['boxes']):.1f}")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
