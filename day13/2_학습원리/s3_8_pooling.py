import numpy as np

a = np.array([[1, 3, 0, 2],                    # 4x4 특징 맵 (숫자가 클수록 무늬가 강하다)
              [4, 2, 1, 0],
              [0, 1, 5, 6],
              [2, 0, 7, 1]])

out = np.zeros((2, 2), dtype=int)              # 결과는 가로세로 절반인 2x2
for r in range(2):                             # 위쪽 줄, 아래쪽 줄
    for c in range(2):                         # 왼쪽 칸, 오른쪽 칸
        block = a[r * 2:r * 2 + 2, c * 2:c * 2 + 2]   # 2x2 칸 하나를 잘라 온다
        out[r, c] = block.max()                # 그중 가장 큰 값만 남긴다
print("풀링 전 4x4:\n", a)
print("풀링 후 2x2:\n", out)

size = 640                                     # 원래 사진 크기
for layer in range(1, 6):                      # 5번 줄여 본다
    size = size // 2                           # 가로세로 절반
    print(f"{layer}번 줄인 뒤: {size}x{size}, 한 칸 = 원래 사진 {640 // size}x{640 // size} 영역")
