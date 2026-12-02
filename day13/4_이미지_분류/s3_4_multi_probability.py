import numpy as np

names = ["정상", "불량"]
shots = np.array([[0.62, 0.38],                       # 1번째 사진: 정상 쪽이지만 애매하다
                  [0.55, 0.45],                       # 2번째: 거의 반반
                  [0.10, 0.90],                       # 3번째: 확실히 불량
                  [0.58, 0.42],                       # 4번째: 애매한 정상
                  [0.20, 0.80]])                      # 5번째: 확실히 불량

votes = [names[i] for i in shots.argmax(axis=1)]      # 장마다 1등 답 = 한 표
majority = max(set(votes), key=votes.count)           # 가장 많이 나온 답
mean = shots.mean(axis=0)                             # 열마다 평균: [정상 평균, 불량 평균]
print("장마다 판정:", votes)
print("다수결:", majority, f"({votes.count(majority)}표/{len(votes)}표)")
print("확률 평균:", mean.round(2).tolist(), "->", names[int(mean.argmax())])
# 장마다 판정: ['정상', '정상', '불량', '정상', '불량']
# 다수결: 정상 (3표/5표)
# 확률 평균: [0.41, 0.59] -> 불량
