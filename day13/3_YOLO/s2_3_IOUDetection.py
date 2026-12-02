def iou(a, b):                                 # 두 박스(xyxy)가 겹치는 정도 (19번 교안)
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

frames = [                                     # 화면마다 검출된 박스 목록
    [[100, 100, 160, 200], [300, 120, 360, 220]],                        # 1번 화면: 물체 2개
    [[110, 102, 170, 202], [295, 125, 355, 225]],                        # 2번 화면: 조금씩 움직였다
    [[121, 104, 181, 204], [500, 100, 560, 200], [290, 130, 350, 230]],  # 3번 화면: 새 물체 등장, 순서도 바뀜
]
tracks = {}                                    # ID: 마지막으로 본 박스
next_id = 1                                    # 다음에 줄 새 번호
for f, boxes in enumerate(frames, 1):          # 화면마다
    result = []                                # 이 화면 박스들에 붙인 ID
    used = set()                               # 이 화면에서 이미 쓴 ID (한 ID를 두 박스에 주지 않게)
    for box in boxes:                          # 박스마다 짝을 찾는다
        best_id, best_iou = None, 0.3          # 0.3 이상 겹쳐야 같은 물체로 본다
        for tid, prev in tracks.items():       # 이전에 본 물체들과 비교
            v = iou(box, prev)
            if tid not in used and v >= best_iou:   # 더 많이 겹치는 짝을 찾으면 바꾼다
                best_id, best_iou = tid, v
        if best_id is None:                    # 짝이 없으면 새 ID를 준다
            best_id = next_id
            next_id += 1
        tracks[best_id] = box                  # 이 ID의 마지막 박스를 갱신
        used.add(best_id)
        result.append(best_id)
    print(f"{f}번째 화면: ID {result}")
