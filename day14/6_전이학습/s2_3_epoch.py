import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 2, 50)                                      # 입력 50개
y = 2.0 * x + rng.normal(0, 0.05, 50)                          # 정답 기울기 2.0 (잡음 조금)

def steps_to_fit(w, lr, max_steps=500):                        # w에서 출발해 정답 근처까지 몇 번 걸리나
    for step in range(1, max_steps + 1):
        grad = np.mean(2 * (w * x - y) * x)                    # 오차가 커지는 방향 (기울기)
        w -= lr * grad                                         # 반대 방향으로 학습률만큼 고친다
        if not np.isfinite(w) or abs(w) > 1e6:                 # 값이 폭발하면
            return "발산", w
        if abs(w - 2.0) < 0.01:                                # 정답과 0.01 이내면 끝
            return step, w
    return f"{max_steps}번 넘음", w

print("학습률 | 처음부터(0에서 출발) | 미세조정(1.8에서 출발)")
for lr in [0.01, 0.1, 0.5, 0.9]:
    s1, _ = steps_to_fit(0.0, lr)
    s2, _ = steps_to_fit(1.8, lr)
    print(f"{lr:>6} | {str(s1):>18s} | {str(s2):>20s}")
# 학습률 | 처음부터(0에서 출발) | 미세조정(1.8에서 출발)
#   0.01 |                169 |                   91
#    0.1 |                 15 |                    8
#    0.5 |                  8 |                    4
#    0.9 |                 발산 |                   발산
