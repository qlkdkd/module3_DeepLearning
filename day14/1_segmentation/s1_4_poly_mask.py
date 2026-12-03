import cv2
import numpy as np

poly = np.array([
    [100, 300], 
    [130, 330], 
    [330, 130], 
    [300, 100]], 
    dtype=np.int32
)   # 대각선 막대의 네 꼭짓점 (x, y)
mask = np.zeros((400, 400), dtype=np.uint8)          # 400x400 빈 마스크 (전부 0)

cv2.fillPoly(mask, [poly], 255)                      # 다각형 안을 255로 칠한다

area = int(np.count_nonzero(mask))                   # 0이 아닌 칸 수 = 마스크 넓이
ys, xs = np.nonzero(mask)                            # 0이 아닌 칸들의 세로 번호, 가로 번호
x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()   # 물체를 감싸는 박스
box_area = int((x2 - x1 + 1) * (y2 - y1 + 1))        # 박스 넓이
print("마스크 넓이:", area, "픽셀")
print("박스:", (int(x1), int(y1), int(x2), int(y2)), " 박스 넓이:", box_area, "픽셀")
print(f"박스 중 실제 물체 비율: {area / box_area:.0%}")

cv2.imshow('mask', mask)
#cv2.imshow('poly', poly)
cv2.waitKey(); cv2.destroyAllWindows()