import numpy as np

def softmax(s):                                # 점수 목록을 합이 1인 확률로 바꾼다
    e = np.exp(s - s.max())                    # e의 점수 제곱 (가장 큰 값을 먼저 빼면 숫자가 너무 커지지 않는다)
    return e / e.sum()                         # 전체 합으로 나눈다

names = ["정상", "불량"]                        # 종류 이름 (점수 순서와 같다)
batch = [[3.0, 0.1], [0.2, 2.5], [0.9, 0.7], [1.5, 1.4], [0.1, 3.2]]   # 사진 5장의 [정상 점수, 불량 점수]
auto, check = 0, 0                             # 자동 판정 건수, 재확인 건수
for s in batch:                                # 사진마다
    p = softmax(np.array(s))                   # 확률로 바꾼다
    i = int(np.argmax(p))                      # 가장 큰 확률의 번호 = 답
    if p[i] < 0.7:                             # 신뢰도가 기준보다 낮으면
        check += 1
        print(f"{s}: 신뢰도 {p[i]:.2f} -> 재확인")
    else:                                      # 기준 이상이면 자동 판정
        auto += 1
        print(f"{s}: 신뢰도 {p[i]:.2f} -> {names[i]}")
print(f"자동 판정 {auto}건, 재확인 {check}건")
