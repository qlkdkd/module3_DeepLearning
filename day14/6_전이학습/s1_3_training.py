import cv2
import numpy as np

def make_data(n, rng):                                     # 줄무늬 사진 n장과 정답(0: 세로, 1: 가로)
    X, y = [], []
    for i in range(n):
        label = i % 2                                      # 세로, 가로를 번갈아
        img = rng.normal(128, 70, (32, 32)).astype(np.float32)   # 잡음이 많은 회색 바탕
        off = int(rng.integers(0, 3))                      # 줄 시작 위치를 조금씩 다르게
        if label == 0:
            img[:, off::4] += 60                           # 4칸마다 세로줄을 밝게
        else:
            img[off::4, :] += 60                           # 4칸마다 가로줄을 밝게
        X.append(np.clip(img, 0, 255))
        y.append(label)
    return np.array(X), np.array(y)

def features(X):                                           # "이미 배운 앞쪽 층": 사진 한 장 -> 숫자 2개
    return np.array([[np.abs(cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)).mean() / 100,    # 가로 방향 변화량 (세로줄에서 큼)
                      np.abs(cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)).mean() / 100]    # 세로 방향 변화량 (가로줄에서 큼)
                     for im in X])

def train(F, y, lr, steps=1000):                           # 마지막 판단을 경사하강법으로 학습
    F = np.hstack([F, np.ones((len(F), 1))])               # 편향용 1을 붙인다
    w = np.zeros(F.shape[1])                               # 가중치 0에서 시작
    for _ in range(steps):
        p = 1 / (1 + np.exp(-F @ w))                       # 시그모이드로 0~1 점수
        w -= lr * F.T @ (p - y) / len(y)                   # 정답과의 차이만큼 고친다
    return w

def accuracy(F, y, w):                                     # 맞힌 비율
    return ((np.hstack([F, np.ones((len(F), 1))]) @ w > 0) == y).mean()

rng = np.random.default_rng(0)
X_test, y_test = make_data(400, rng)                       # 시험 사진 400장
pixels = lambda X: X.reshape(len(X), -1) / 255 - 0.5       # "처음부터": 픽셀 1,024개를 그대로
print("학습 사진 수 | 전이학습 방식 | 처음부터 방식")
for n in [4, 10, 40, 200, 1000]:
    X_tr, y_tr = make_data(n, rng)                         # 학습 사진 n장
    a1 = accuracy(features(X_test), y_test, train(features(X_tr), y_tr, lr=0.5))
    a2 = accuracy(pixels(X_test), y_test, train(pixels(X_tr), y_tr, lr=0.1))
    print(f"{n:>11d} | {a1:>12.1%} | {a2:>12.1%}")
# 학습 사진 수 | 전이학습 방식 | 처음부터 방식
#           4 |       100.0% |        58.8%
#          10 |       100.0% |        71.5%
#          40 |       100.0% |        73.2%
#         200 |       100.0% |        97.2%
#        1000 |       100.0% |        99.8%
