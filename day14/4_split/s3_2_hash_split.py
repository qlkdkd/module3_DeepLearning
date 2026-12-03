import hashlib

def assign(group):                                                      # 그룹 이름으로 분할을 정한다
    h = int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 100   # 이름의 해시를 0~99 숫자로 (이름이 같으면 늘 같은 값)
    return "train" if h < 70 else "val" if h < 90 else "test"

old = ["vid01", "vid02", "vid03", "vid04", "vid05", "vid06"]            # 지난달까지의 영상
before = {g: assign(g) for g in old}
new = old + ["vid07", "vid08", "vid09"]                                 # 이번 달 영상 3개 추가
after = {g: assign(g) for g in new}
print("기존 영상 배정:", before)
print("추가 후 기존 영상의 분할이 바뀐 수:", sum(before[g] != after[g] for g in old))
print("새 영상 배정:", {g: after[g] for g in new if g not in old})
# 기존 영상 배정: {'vid01': 'train', 'vid02': 'train', 'vid03': 'train', 'vid04': 'val', 'vid05': 'train', 'vid06': 'train'}
# 추가 후 기존 영상의 분할이 바뀐 수: 0
# 새 영상 배정: {'vid07': 'test', 'vid08': 'train', 'vid09': 'train'}
