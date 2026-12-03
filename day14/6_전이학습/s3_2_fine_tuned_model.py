import os
import cv2
import numpy as np
from ultralytics import YOLO

#best_path = os.path.join("runs_ft", "shapes", "weights", "best.pt")   # 2-5의 결과

best_path = r"C:\Users\Admin\Desktop\workspace\module3_DeepLearning\runs\detect\runs_ft\shapes\weights\best.pt"
if not os.path.exists(best_path):
    print("best.pt가 없다. 2-5의 학습을 먼저 실행한다.")
    raise SystemExit

img = np.full((320, 320, 3), 128, np.uint8)                    # 새 시험 사진
cv2.rectangle(img, (40, 60), (110, 130), (0, 0, 200), -1)      # 빨간 사각형
cv2.circle(img, (220, 200), 40, (200, 0, 0), -1)               # 파란 원

for name, path in [("미세조정 모델", best_path), ("사전학습 모델", "yolo11n.pt")]:
    model = YOLO(path)
    r = model(img, conf=0.25, verbose=False)[0]                # 검출
    found = [(model.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]   # (이름, 신뢰도) 목록
    print(f"{name}: 종류 {len(model.names)}개, 검출 {found}")
# 예: 미세조정 모델: 종류 2개, 검출 [('circle', 0.82), ('square', 0.77)]
# 예: 사전학습 모델: 종류 80개, 검출 []
