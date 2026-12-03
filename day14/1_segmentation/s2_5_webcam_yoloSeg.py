import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")                 # 세그멘테이션 모델

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

rows = []                                      # 마지막 화면의 (이름, 마스크 넓이, 박스 넓이)
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    r = model(frame, conf=0.4, verbose=False)[0]   # 세그멘테이션 결과
    view = r.plot()                            # 마스크와 박스가 그려진 사본
    rows = []
    if r.masks is not None:                    # 찾은 물체가 있으면
        for poly, box, k in zip(r.masks.xy, r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):   # 물체마다 (윤곽 점들, 박스, 종류)
            area = cv2.contourArea(np.asarray(poly, np.float32))   # 윤곽 안 넓이 = 마스크 넓이 (원본 픽셀 기준)
            x1, y1, x2, y2 = box
            box_area = (x2 - x1) * (y2 - y1)   # 박스 넓이
            rows.append((r.names[int(k)], int(area), int(box_area)))   # 표 한 줄
            cv2.putText(view, f"{area / max(box_area, 1):.0%}", (int(x1), int(y2) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # 박스 아래쪽에 채움 비율
    cv2.imshow("segment", view)                # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

for name, a, b in rows:                        # 마지막 화면의 물체별 넓이
    print(f"{name}: 마스크 {a}px, 박스 {b}px, 채움 {a / max(b, 1):.0%}")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
