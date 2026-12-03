import csv
import os
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

root = os.path.abspath("shapes_dataset")

def make_dataset():                                            # 2-5와 같은 가짜 데이터셋
    rng = np.random.default_rng(0)
    for split, n in [("train", 40), ("val", 10)]:
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
        for i in range(n):
            img = np.full((320, 320, 3), 128, np.uint8)
            lines = []
            for _ in range(int(rng.integers(1, 4))):
                c, s = int(rng.integers(0, 2)), int(rng.integers(30, 70))
                x, y = int(rng.integers(s, 320 - s)), int(rng.integers(s, 320 - s))
                if c == 0:
                    cv2.rectangle(img, (x - s // 2, y - s // 2), (x + s // 2, y + s // 2), (0, 0, 200), -1)
                else:
                    cv2.circle(img, (x, y), s // 2, (200, 0, 0), -1)
                lines.append(f"{c} {x / 320:.6f} {y / 320:.6f} {s / 320:.6f} {s / 320:.6f}")
            cv2.imwrite(os.path.join(root, "images", split, f"{i:03d}.jpg"), img)
            with open(os.path.join(root, "labels", split, f"{i:03d}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
    with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": root, "train": "images/train", "val": "images/val", "names": {0: "square", 1: "circle"}}, f, sort_keys=False)

# 1. 데이터셋 확인
if not os.path.exists(os.path.join(root, "data.yaml")):
    make_dataset()
for split in ["train", "val"]:
    n_img = len(os.listdir(os.path.join(root, "images", split)))
    n_lbl = len(os.listdir(os.path.join(root, "labels", split)))
    print(f"{split}: 사진 {n_img}장, 라벨 {n_lbl}개 {'(짝 맞음)' if n_img == n_lbl else '(짝 안 맞음)'}")

# 2. 실험 정의: freeze만 다르다
common = dict(data=os.path.join(root, "data.yaml"), epochs=10, imgsz=320, batch=8, optimizer="SGD", lr0=0.005,
              project="runs_cmp", exist_ok=True, verbose=False)      # 두 실험에 똑같이 쓰는 설정
experiments = {"freeze10": 10, "freeze0": 0}                         # 실험 이름: freeze 값

# 3. 학습, 평가, 기록
log_path = "runs_cmp_log.csv"
rows = []
for name, freeze in experiments.items():
    model = YOLO("yolo11n.pt")                                       # 실험마다 같은 출발점에서
    result = model.train(name=name, freeze=freeze, **common)         # **common: 사전의 설정을 그대로 넘긴다
    best = os.path.join(str(result.save_dir), "weights", "best.pt")
    metrics = YOLO(best).val(data=common["data"], imgsz=320, verbose=False)   # best.pt로 검증용 평가
    rows.append({"name": name, "freeze": freeze, "map50": round(float(metrics.box.map50), 3),
                 "map50_95": round(float(metrics.box.map), 3), "weights": best})
    print(f"{name}: mAP50 {rows[-1]['map50']}, mAP50-95 {rows[-1]['map50_95']}")

with open(log_path, "w", newline="", encoding="utf-8-sig") as f:    # 기록표 저장 (엑셀용 utf-8-sig)
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# 4. 비교
a, b = rows
print(f"mAP50-95 차이({b['name']} - {a['name']}): {b['map50_95'] - a['map50_95']:+.3f}")
winner = max(rows, key=lambda r: r["map50_95"])                    # mAP50-95가 높은 실험
print(f"선택: {winner['name']} -> {winner['weights']}")
# 예: train: 사진 40장, 라벨 40개 (짝 맞음)
# 예: val: 사진 10장, 라벨 10개 (짝 맞음)
# 예: freeze10: mAP50 0.62, mAP50-95 0.41
# 예: freeze0: mAP50 0.78, mAP50-95 0.55
# 예: mAP50-95 차이(freeze0 - freeze10): +0.140
# 예: 선택: freeze0 -> runs_cmp/freeze0/weights/best.pt   (컴퓨터와 버전에 따라 다름)
