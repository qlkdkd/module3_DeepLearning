import numpy as np
import cv2

img = np.zeros((6, 6))                         # 6x6 사진, 처음에는 전부 0(어두움)
img[:, 3:] = 1                                 # 오른쪽 3칸을 1(밝음)로 바꾼다
print("사진:\n", img.astype(int))              # 사진 숫자를 정수로 보여 준다

k = np.array([[-1, 0, 1],                      # 세로 경계 필터
              [-1, 0, 1],                      # 왼쪽은 빼고 오른쪽은 더한다
              [-1, 0, 1]])

fmap = np.zeros((4, 4))                        # 6x6에 3x3을 옮기면 가로세로 4칸씩 나온다
for r in range(4):                             # 위에서 아래로 한 칸씩
    for c in range(4):                         # 왼쪽에서 오른쪽으로 한 칸씩
        patch = img[r:r + 3, c:c + 3]          # 지금 위치의 3x3 조각을 잘라 온다
        fmap[r, c] = np.sum(patch * k)         # 겹친 칸끼리 곱해서 모두 더한다
print("특징 맵:\n", fmap.astype(int))          # 대조 결과를 위치별로 보여 준다

cv2.imshow('origin', cv2.resize(np.array(img*255, np.uint8), (0,0), fx=100, fy=100, interpolation=cv2.INTER_NEAREST))
cv2.imshow('conv result', cv2.resize(np.array(fmap*255, np.uint8), (0, 0), fx=100, fy=100, interpolation=cv2.INTER_NEAREST))
cv2.waitKey()
cv2.destroyAllWindows()