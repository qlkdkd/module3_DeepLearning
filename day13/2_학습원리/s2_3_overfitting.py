import numpy as np

rng = np.random.default_rng(3)                         # 무작위 값을 매번 같게 만든다
x = np.linspace(0, 1, 12)                              # x 값 12개: 0부터 1까지 같은 간격
y = 2 * x + 1 + rng.normal(0, 0.15, x.size)            # 실제 관계는 직선(2x+1)이고 잡티가 섞였다
idx = rng.permutation(x.size)                          # 번호 12개를 섞는다
tr, va = idx[:8], idx[8:]                              # 앞 8개는 학습용, 뒤 4개는 검증용

for deg in [1, 3, 7]:                                  # 복잡도 1(곧은 자), 3, 7(많이 휘는 자)
    coef = np.polyfit(x[tr], y[tr], deg)               # 학습용 8개에 가장 잘 맞는 선을 찾는다
    err_tr = np.mean((np.polyval(coef, x[tr]) - y[tr]) ** 2)   # 학습용에서의 오차
    err_va = np.mean((np.polyval(coef, x[va]) - y[va]) ** 2)   # 검증용에서의 오차
    print(f"복잡도 {deg}: 학습 오차 {err_tr:.4f}, 검증 오차 {err_va:.4f}")
