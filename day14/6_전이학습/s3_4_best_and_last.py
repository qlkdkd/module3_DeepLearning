import os
import cv2
import numpy as np
from ultralytics import YOLO

RUN = r"C:\Users\Admin\Desktop\workspace\module3_DeepLearning\runs\detect\runs_ft\shapes"                     
paths = {name: os.path.join(RUN, "weights", f"{name}.pt") for name in ("best", "last")}   # 두 가중치 경로
models = {name: YOLO(p if os.path.exists(p) else "yolo11n.pt") for name, p in paths.items()}   # 없으면 사전학습 모델로
print({name: (p if os.path.exists(p) else "없음 -> yolo11n.pt") for name, p in paths.items()})

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

counts = {"best": [], "last": []}              # 프레임마다 검출 수
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    views = []                                 # 두 모델의 결과 화면
    for name, m in models.items():             # 두 모델로 같은 화면을 검출
        r = m(frame, conf=0.35, verbose=False)[0]   # 검출 결과
        counts[name].append(len(r.boxes))      # 검출 수 기록
        v = cv2.resize(r.plot(), (480, 360))   # 나란히 보이게 줄인다
        cv2.putText(v, f"{name}.pt  boxes {len(r.boxes)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # 모델 이름과 검출 수
        views.append(v)
    cv2.imshow("best | last", np.hstack(views))   # 왼쪽 best, 오른쪽 last
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

for name, c in counts.items():                 # 모델별 평균 검출 수
    if c:
        print(f"{name}.pt: 평균 검출 {np.mean(c):.2f}개")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
