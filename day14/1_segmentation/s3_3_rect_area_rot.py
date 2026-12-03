import cv2
import numpy as np

mm_per_px = 0.5                                            # 1픽셀 = 0.5mm
mask = np.zeros((300, 300), dtype=np.uint8)                # 빈 마스크
rect = ((150, 150), (120, 40), 30)                         # 회전 사각형: 가운데, (가로, 세로) 픽셀, 회전 각도
box = cv2.boxPoints(rect).astype(np.int32)                 # 회전 사각형의 네 꼭짓점
cv2.fillPoly(mask, [box], 255)                             # 부품 마스크를 만든다

area_mm2 = np.count_nonzero(mask) * mm_per_px ** 2         # 넓이: 픽셀 수 × 0.5 × 0.5
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # 마스크의 윤곽
(cx, cy), (rw, rh), angle = cv2.minAreaRect(contours[0])  # 윤곽을 가장 작게 감싸는 회전 사각형
length, width = max(rw, rh) * mm_per_px, min(rw, rh) * mm_per_px   # 긴 변이 길이, 짧은 변이 폭

ys, xs = np.nonzero(mask)                                  # 비교용: 화면 축에 맞춘 박스
print(f"넓이: {area_mm2:.0f}mm² (실제 {60 * 20}mm²)")
print(f"회전 사각형으로 잰 길이 {length:.1f}mm, 폭 {width:.1f}mm")
print(f"박스로 잰 가로 {(xs.max() - xs.min() + 1) * mm_per_px:.1f}mm, 세로 {(ys.max() - ys.min() + 1) * mm_per_px:.1f}mm")
# 넓이: 1236mm² (실제 1200mm²)
# 회전 사각형으로 잰 길이 60.1mm, 폭 20.6mm
# 박스로 잰 가로 62.0mm, 세로 48.0mm

cv2.imshow('origin', mask); cv2.waitKey(); cv2.destroyAllWindows()
