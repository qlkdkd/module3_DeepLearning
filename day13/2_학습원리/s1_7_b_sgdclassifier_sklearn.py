import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss

# 1. 데이터 생성 (동일)
rng = np.random.default_rng(0)
good = np.column_stack([rng.normal(0.7, 0.08, 50), rng.normal(0.5, 0.08, 50)])
bad = np.column_stack([rng.normal(0.4, 0.08, 50), rng.normal(0.3, 0.08, 50)])
X = np.vstack([good, bad])
y = np.array([0] * 50 + [1] * 50)

# 2. 모델 설정 (원본과 동일한 조건)
model = SGDClassifier(
    loss="log_loss",           # 시그모이드 + 크로스 엔트로피(벌점)
    penalty=None,              # 규제 없음
    learning_rate="constant",  # 고정 학습률 사용
    eta0=1.0,                  # 학습률 = 1.0
    random_state=0
)

# 3. 301번 반복 학습 (100번마다 출력)
for epoch in range(301):
    model.partial_fit(X, y, classes=[0, 1])  # 1 에포크씩 점진적 학습
    
    if epoch % 100 == 0:
        p = model.predict_proba(X)[:, 1]
        loss = log_loss(y, p)
        acc = model.score(X, y)
        print(f"{epoch:3d}번째: 벌점 {loss:.3f}, 정답률 {acc:.0%}")

print("학습된 가중치:", model.coef_[0].round(2), " 편향:", round(model.intercept_[0], 2))
