import os
import tempfile
import cv2
import numpy as np

d = tempfile.mkdtemp()                                          # 임시 폴더
with open(os.path.join(d, "part_001.txt"), "w", encoding="utf-8") as f:   # 1-3에서 만든 라벨을 파일로 저장
    f.write("0 0.412500 0.402778 0.200000 0.250000\n1 0.742188 0.777778 0.078125 0.166667\n")
names = {0: "bolt", 1: "nut"}                                   # 종류 번호와 이름의 짝 (data.yaml에 적는 내용)

img = np.full((720, 1280, 3), 50, np.uint8)                     # 실제로는 cv2.imread로 원래 사진을 읽는다
H, W = img.shape[:2]                                            # 사진 세로, 가로
with open(os.path.join(d, "part_001.txt"), encoding="utf-8") as f:
    for line in f:                                              # 한 줄 = 물체 하나
        cls, cx, cy, w, h = line.split()                        # 공백으로 나눠 숫자 5개
        cls, cx, cy, w, h = int(cls), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H   # 0~1 값을 픽셀로 되돌린다
        x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)       # 가운데와 크기 -> 왼쪽 위, 오른쪽 아래
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 박스 그리기
        cv2.putText(img, names[cls], (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        print(f"{names[cls]}: 픽셀 박스 ({x1}, {y1}) - ({x2}, {y2})")
cv2.imwrite(os.path.join(d, "check.jpg"), img)                  # 확인용 사진 저장
print("확인용 사진 저장:", os.path.exists(os.path.join(d, "check.jpg")))
# bolt: 픽셀 박스 (400, 200) - (656, 380)
# nut: 픽셀 박스 (900, 500) - (1000, 620)
# 확인용 사진 저장: True
