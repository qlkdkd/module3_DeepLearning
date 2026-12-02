import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)                         # 무작위 값을 매번 같게 만든다
good = np.column_stack([rng.normal(0.7, 0.08, 50),     # 정상 50개: 밝기 0.7 근처
                        rng.normal(0.5, 0.08, 50)])    #            면적 0.5 근처
bad = np.column_stack([rng.normal(0.4, 0.08, 50),      # 불량 50개: 밝기 0.4 근처
                       rng.normal(0.3, 0.08, 50)])     #            면적 0.3 근처
X = np.vstack([good, bad])                             # 100개를 한 표로 합친다 (100행 2열)
y = np.array([0] * 50 + [1] * 50)                      # 정답: 정상 0, 불량 1

print(X.shape, y.shape)
print(X[0])

lr = LogisticRegression()
model = lr.fit(X, y)
print(model.coef_, model.intercept_)

print(model.score(X, y))
print(model.n_iter_)

print(model.predict(np.array([[0.7, 0.5]])))
print(model.predict(np.array([[0.1, 0.1]])))