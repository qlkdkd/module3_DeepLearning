import cv2
import numpy as np

rng = np.random.default_rng(1)                                 # 무작위 값을 매번 같게
clean = np.zeros((200, 200), dtype=np.uint8)
cv2.circle(clean, (100, 100), 60, 255, -1)                     # 깨끗한 원판 마스크
noisy = clean.copy()                                           # 잡티를 넣을 복사본
for _ in range(40):                                            # 바깥 점 잡티 40개
    x, y = rng.integers(0, 200, 2)
    cv2.circle(noisy, (int(x), int(y)), 2, 255, -1)
for _ in range(15):                                            # 안쪽 작은 구멍 15개
    x, y = rng.integers(60, 140, 2)
    cv2.circle(noisy, (int(x), int(y)), 2, 0, -1)

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))       # 7x7 원형 도구 (이보다 작은 점, 구멍을 정리한다)
fixed = cv2.morphologyEx(noisy, cv2.MORPH_OPEN, k)            # 열림: 작은 점 없애기
fixed = cv2.morphologyEx(fixed, cv2.MORPH_CLOSE, k)           # 닫힘: 작은 구멍 메우기
for name, m in [("원래 원판", clean), ("잡티 섞임", noisy), ("정리 후", fixed)]:
    n, _ = cv2.connectedComponents(m)                          # 붙어 있는 덩어리 수 (배경 포함)
    print(f"{name}: 덩어리 {n - 1}개, 넓이 {np.count_nonzero(m)}px")   # 배경 1개를 빼고 출력
# 원래 원판: 덩어리 1개, 넓이 11289px
# 잡티 섞임: 덩어리 27개, 넓이 11450px
# 정리 후: 덩어리 1개, 넓이 11287px
