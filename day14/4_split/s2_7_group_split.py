import numpy as np

files = [f"vid{v:02d}_frame{f:04d}.jpg"\
          for v in range(10) \
            for f in range(0, 300, 30)]   # 영상 10개, 영상마다 10장


groups = sorted({f.split("_")[0] for f in files})          # 파일 이름 앞부분(vid00 등)만 모은 영상 목록
rng = np.random.default_rng(7)

# 무작위로 섞기
order = rng.permutation(groups).tolist()                   # 사진이 아니라 영상을 섞는다
n_train = int(len(groups) * 0.7)                           # 영상 7개
train_groups = set(order[:n_train])                        # 학습에 쓸 영상
train = [f for f in files if f.split("_")[0] in train_groups]       # 학습 영상의 사진 전부
val = [f for f in files if f.split("_")[0] not in train_groups]     # 나머지 영상의 사진 전부

print("학습 영상:", sorted(train_groups))
print(f"학습 {len(train)}장, 검증 {len(val)}장")
both = {f.split("_")[0] for f in train} & {f.split("_")[0] for f in val}   # 양쪽에 다 나온 영상
print("양쪽에 걸친 영상:", sorted(both))
# 학습 영상: ['vid00', 'vid01', 'vid02', 'vid03', 'vid06', 'vid07', 'vid08']
# 학습 70장, 검증 30장
# 양쪽에 걸친 영상: []
