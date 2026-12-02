import cv2
import numpy as np

def pad_to_square(img, value=114):                     # 회색(114)으로 채워 정사각형을 만든다
    h, w = img.shape[:2]
    s = max(h, w)                                      # 긴 쪽 길이로 정사각형 크기를 정한다
    out = np.full((s, s, 3), value, dtype=img.dtype)   # 회색으로 채운 정사각형
    y0, x0 = (s - h) // 2, (s - w) // 2                # 원래 사진을 놓을 위치 (가운데)
    out[y0:y0 + h, x0:x0 + w] = img                    # 가운데에 원래 사진을 붙인다
    return out

crop = np.zeros((100, 300, 3), dtype=np.uint8)         # 세로 100, 가로 300 검은 사진
cv2.circle(crop, (150, 50), 40, (255, 255, 255), -1)   # 가운데에 지름 80의 흰 원

stretched = cv2.resize(crop, (224, 224))               # 방법 1: 그냥 늘리기
padded = cv2.resize(pad_to_square(crop), (224, 224))   # 방법 2: 패딩 후 줄이기
for name, im in [("늘리기", stretched), ("패딩", padded)]:
    ys, xs = np.where(im[:, :, 0] > 128)               # 흰 원에 해당하는 픽셀 위치들
    print(f"{name}: 원의 가로 {xs.max() - xs.min() + 1}px, 세로 {ys.max() - ys.min() + 1}px")
# 늘리기: 원의 가로 61px, 세로 181px
# 패딩: 원의 가로 61px, 세로 61px


cv2.imshow('padded', padded)
cv2.imshow('stretched', stretched)
cv2.waitKey()
cv2.destroyAllWindows()