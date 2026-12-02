import numpy as np

names = ["정상", "긁힘", "찍힘", "얼룩", "변형"]          # 종류 이름
scores = np.array([1.2, 2.9, 2.5, 0.3, -0.5])            # 모델이 낸 날것의 점수

probs = np.exp(scores - scores.max())                    # 소프트맥스 1단계: e의 점수 제곱
probs /= probs.sum()                                     # 소프트맥스 2단계: 합으로 나눠 합을 1로
order = np.argsort(probs)[::-1]                          # 확률이 큰 순서의 번호 (작은 순서로 정렬한 뒤 뒤집기)

print("확률:", {n: round(float(p), 3) for n, p in zip(names, probs)})
print("top-1:", names[order[0]], f"{probs[order[0]]:.2f}")                       # 맨 앞 = 1등
print("top-3:", [(names[i], round(float(probs[i]), 2)) for i in order[:3]])      # 앞에서 3개
# 확률: {'정상': 0.093, '긁힘': 0.51, '찍힘': 0.342, '얼룩': 0.038, '변형': 0.017}
# top-1: 긁힘 0.51
# top-3: [('긁힘', 0.51), ('찍힘', 0.34), ('정상', 0.09)]
