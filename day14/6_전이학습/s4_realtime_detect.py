import os
import time
from collections import Counter
import cv2
from ultralytics import YOLO

#best_path = os.path.join("runs_ft", "shapes", "weights", "best.pt")

best_path = r'C:\Users\Admin\Desktop\workspace\module3_DeepLearning\runs\detect\runs_ft\shapes\weights\best.pt'
model_path = best_path if os.path.exists(best_path) else "yolo11n.pt"   # 내 모델이 없으면 사전학습 모델
model = YOLO(model_path)
print("사용 모델:", model_path, " 종류:", list(model.names.values())[:5])   # 종류 이름을 꼭 확인한다 (3-3)

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

conf = 0.4                                                   # 신뢰도 기준
prev = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model(frame, conf=conf, imgsz=320, verbose=False)[0] # 학습할 때와 같은 크기(320)로 검출
    view = r.plot()                                          # 박스를 그린 사진
    counts = Counter(model.names[int(c)] for c in r.boxes.cls.cpu().numpy())   # 종류별 개수
    now = time.time()
    fps = 1 / max(now - prev, 1e-6)                          # 한 장 처리에 걸린 시간으로 FPS 계산
    prev = now
    cv2.putText(view, f"{os.path.basename(model_path)}  conf {conf:.2f}  {fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(view, str(dict(counts)), (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(view, "+/-: conf  q: quit", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imshow("fine-tuned model", view)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("+"), ord("=")):                          # conf 올리기
        conf = min(0.95, conf + 0.05)
    elif key == ord("-"):                                    # conf 내리기
        conf = max(0.05, conf - 0.05)
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
