def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b                         # 꼭짓점 두 개를 꺼낸다
    return [x1, y1, x2 - x1, y2 - y1]          # 왼쪽 위는 그대로, 너비와 높이는 빼서 구한다

def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]   # 가운데는 두 꼭짓점의 평균

def cxcywh_to_xyxy(b):
    cx, cy, w, h = b                           # 가운데와 크기를 꺼낸다
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]   # 가운데에서 절반씩 빼고 더한다

box = [40, 60, 160, 180]                       # xyxy 방식의 박스
print("꼭짓점 두 개(xyxy):", box)
print("왼쪽 위+크기(xywh):", xyxy_to_xywh(box))
print("가운데+크기(cxcywh):", xyxy_to_cxcywh(box))
print("다시 꼭짓점으로:", cxcywh_to_xyxy(xyxy_to_cxcywh(box)))   # 바꿨다가 되돌려도 같은지 확인
