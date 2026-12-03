import os
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

root = os.path.abspath("shapes_dataset") # 데이터셋 폴더 (절대 경로)
rng = np.random.default_rng(0)


# 데이터 생성
for split, n in [("train", 40), ("val", 10)]:                  # 학습용 40장, 검증용 10장
    os.makedirs(os.path.join(root, "images", split), exist_ok=True)
    os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
    for i in range(n):
        img = np.full((320, 320, 3), 128, np.uint8)            # 회색 배경
        lines = []
        for _ in range(int(rng.integers(1, 4))):               # 도형 1~3개
            c = int(rng.integers(0, 2))                        # 0: 사각형, 1: 원
            s = int(rng.integers(30, 70))                      # 크기
            x, y = int(rng.integers(s, 320 - s)), int(rng.integers(s, 320 - s))   # 가운데 위치
            if c == 0:
                cv2.rectangle(img, (x - s // 2, y - s // 2), (x + s // 2, y + s // 2), (0, 0, 200), -1)
            else:
                cv2.circle(img, (x, y), s // 2, (200, 0, 0), -1)
            lines.append(f"{c} {x / 320:.6f} {y / 320:.6f} {s / 320:.6f} {s / 320:.6f}")   # YOLO 라벨 한 줄
        cv2.imwrite(os.path.join(root, "images", split, f"{i:03d}.jpg"), img)
        with open(os.path.join(root, "labels", split, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

# yaml 데이터 구성
with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as f:   # 26번 교안의 data.yaml
    yaml.safe_dump({"path": root, "train": "images/train", "val": "images/val", "names": {0: "square", 1: "circle"}}, f, sort_keys=False)


# 미세조정
model = YOLO("yolo11n.pt")                                     # 사전학습 가중치에서 출발 (경력직)
results = model.train(
    data=os.path.join(root, "data.yaml"),
    epochs=5,               # 연습이라 짧게. 실제로는 50~100
    imgsz=320,              # 학습할 때 사진 크기
    batch=8,                # 한 번에 묶어 계산할 사진 수
    freeze=10,              # 앞쪽 10개 층 고정
    optimizer="SGD",        # lr0를 직접 쓰려면 최적화 방법을 함께 정한다
    lr0=0.005,              # 처음 학습률 (작게)
    patience=3,             # 3번 연속 나아지지 않으면 멈춤
    project="runs_ft",      # 결과를 저장할 큰 폴더
    name="shapes",          # 이번 실험 이름 (runs_ft/shapes)
    exist_ok=True,          # 같은 이름이 있으면 덮어쓴다
    verbose=False,
)
print("결과 폴더:", results.save_dir)
print(f"검증 mAP50: {results.box.map50:.3f}, mAP50-95: {results.box.map:.3f}")
# 예: 결과 폴더: runs_ft/shapes
# 예: 검증 mAP50: 0.71, mAP50-95: 0.52   (컴퓨터와 버전에 따라 다름)
