import hashlib
import os
import shutil
import tempfile
from collections import defaultdict
import cv2
import numpy as np

d = tempfile.mkdtemp()                                        # 임시 폴더
rng = np.random.default_rng(0)
for i in range(4):                                            # 서로 다른 사진 4장을 저장
    cv2.imwrite(os.path.join(d, f"img_{i}.png"), rng.integers(0, 256, (50, 50), dtype=np.uint8))
shutil.copy(os.path.join(d, "img_1.png"), os.path.join(d, "copy_of_1.png"))     # 이름만 다른 같은 파일
shutil.copy(os.path.join(d, "img_3.png"), os.path.join(d, "img_3_backup.png"))  # 이름만 다른 같은 파일

def file_hash(path):                                          # 파일 내용 전체로 해시(지문)를 만든다
    with open(path, "rb") as f:                               # 사진도 글자가 아닌 바이트로 읽는다
        return hashlib.md5(f.read()).hexdigest()

groups = defaultdict(list)                                    # 해시값: [그 해시를 가진 파일 이름들]
for name in sorted(os.listdir(d)):
    groups[file_hash(os.path.join(d, name))].append(name)
dups = [names for names in groups.values() if len(names) > 1] # 파일이 2개 이상인 해시 = 중복
print("전체 파일:", sum(len(v) for v in groups.values()), "개, 서로 다른 내용:", len(groups), "개")
for names in dups:
    print("  같은 파일:", names)
# 전체 파일: 6 개, 서로 다른 내용: 4 개
#   같은 파일: ['copy_of_1.png', 'img_1.png']
#   같은 파일: ['img_3.png', 'img_3_backup.png']
