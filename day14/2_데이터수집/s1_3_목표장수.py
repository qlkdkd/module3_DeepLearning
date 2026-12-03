from collections import Counter
from itertools import product

records = ([("낮", "정면", "정상")] * 120 + [("낮", "비스듬히", "정상")] * 45 + [("밤", "정면", "정상")] * 32
           + [("낮", "정면", "긁힘")] * 38 + [("밤", "비스듬히", "긁힘")] * 6 + [("역광", "정면", "찍힘")] * 12)
                                                   # 사진마다 (조명, 각도, 상태) 기록
count = Counter(records)                           # 조합별로 몇 장인지 센다
target = 30                                        # 칸마다 목표 장수
cells = list(product(["낮", "밤", "역광"], ["정면", "비스듬히"], ["정상", "긁힘", "찍힘"]))   # 18칸 전부 (모든 조합)

short = [(c, count.get(c, 0)) for c in cells if count.get(c, 0) < target]   # 목표에 못 미친 칸과 장수
print(f"전체 {len(records)}장, 목표를 채운 칸 {len(cells) - len(short)}/{len(cells)}칸")
for c, n in sorted(short, key=lambda x: x[1])[:6]:     # 가장 부족한 칸부터 6개만 출력
    print(f"  {' / '.join(c)}: {n}장 (부족 {target - n}장)")
print("부족한 장수 합계:", sum(target - n for _, n in short))
