import cv2
import numpy as np

h, w = 240, 320                                                # 화면 크기
frame = np.full((h, w, 3), 90, dtype=np.uint8)                 # 회색 화면
polys = [np.array([[40, 60], [120, 50], [140, 150], [60, 180]], dtype=np.float32),   # 물체 1 윤곽 (r.masks.xy와 같은 모양)
         np.array([[180, 80], [280, 70], [290, 200], [200, 210]], dtype=np.float32)] # 물체 2 윤곽
names = ["box", "bag"]                                         # 물체 이름
colors = [(0, 200, 255), (255, 100, 0)]                        # 물체마다 칠할 색 (BGR)

overlay = frame.copy()                                         # 색칠용 복사본
for poly, name, color in zip(polys, names, colors):           # 물체마다
    mask = np.zeros((h, w), dtype=np.uint8)                    # 빈 마스크
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)           # 다각형 안을 칠한다
    overlay[mask > 0] = color                                  # 마스크 자리만 색으로 바꾼다
    print(f"{name}: 넓이 {np.count_nonzero(mask)}px, 화면의 {np.count_nonzero(mask) / (h * w):.1%}")
view = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)            # 원래 화면과 반씩 섞는다 = 반투명
print("섞은 뒤 첫 물체 안쪽 픽셀 값:", view[100, 90].tolist(), " 배경 픽셀 값:", view[10, 10].tolist())
# box: 넓이 9401px, 화면의 12.2%
# bag: 넓이 12721px, 화면의 16.6%
# 섞은 뒤 첫 물체 안쪽 픽셀 값: [45, 145, 172]  배경 픽셀 값: [90, 90, 90]

cv2.imshow('original', overlay)
cv2.imshow('view', view)
cv2.waitKey(); cv2.destroyAllWindows()