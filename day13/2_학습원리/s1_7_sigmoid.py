import numpy as np

rng = np.random.default_rng(0)                         # 무작위 값을 매번 같게 만든다
good = np.column_stack([rng.normal(0.7, 0.08, 50),     # 정상 50개: 밝기 0.7 근처
                        rng.normal(0.5, 0.08, 50)])    #            면적 0.5 근처
bad = np.column_stack([rng.normal(0.4, 0.08, 50),      # 불량 50개: 밝기 0.4 근처
                       rng.normal(0.3, 0.08, 50)])     #            면적 0.3 근처
X = np.vstack([good, bad])                             # 100개를 한 표로 합친다 (100행 2열)
y = np.array([0] * 50 + [1] * 50)                      # 정답: 정상 0, 불량 1

w = np.zeros(2)                                        # 가중치 2개 (밝기용, 면적용), 0에서 시작
b = 0.0                                                # 편향 1개, 0에서 시작
lr = 1.0                                               # 학습률

for epoch in range(301):                               # 100개 전체를 301번 반복해서 본다
    p = 1 / (1 + np.exp(-(X @ w + b)))                 # 1. 예측: 곱하고 더한 뒤 시그모이드로 0~1
    loss = -np.mean(y * np.log(p + 1e-9)               # 2. 채점: 정답 1인데 p가 작으면 벌점이 크고
                    + (1 - y) * np.log(1 - p + 1e-9))  #          정답 0인데 p가 크면 벌점이 크다
    grad_w = X.T @ (p - y) / len(y)                    # 가중치 2개의 기울기
    grad_b = np.mean(p - y)                            # 편향의 기울기
    w = w - lr * grad_w                                # 3. 수정: 가중치 고치기
    b = b - lr * grad_b                                #          편향 고치기
    if epoch % 100 == 0:                               # 100번마다 상태를 출력한다
        acc = np.mean((p > 0.5) == y)                  # 0.5보다 크면 불량으로 보고 정답률 계산
        print(f"{epoch:3d}번째: 벌점 {loss:.3f}, 정답률 {acc:.0%}")
print("학습된 가중치:", w.round(2), " 편향:", round(b, 2))
