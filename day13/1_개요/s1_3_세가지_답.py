import numpy as np


# 분류: 사진 한 장에 답 하나
cls_result = {"name": "불량", "conf": 0.93} # 이름과 확신 점수


# 검출: 물체마다 이름, 확신 점수, 박스 [x1, y1, x2, y2]
det_result = [
    {"name": "box", "conf": 0.91, "xyxy": [40, 60, 160, 180]}, # 첫 번째 물체
    {"name": "box", "conf": 0.88, "xyxy": [200, 50, 330, 170]}, # 두 번째 물체
]


# 세그멘테이션: 물체마다 사진과 같은 크기의 마스크(물체 자리가 1)
mask = np.zeros((240, 360), dtype=np.uint8)    # 사진 크기(세로 240, 가로 360)의 0으로 된 표
mask[60:180, 40:160] = 1        # 물체가 있는 자리만 1로 칠한다
seg_result = [{"name": "stain", "conf": 0.85, "mask": mask}]


print("분류 결과:", cls_result["name"], cls_result["conf"])
print("검출된 물체 수:", len(det_result))      # 목록 길이가 곧 개수다
for d in det_result:      # 물체마다
    x1, y1, x2, y2 = d["xyxy"]        # 박스 꼭짓점 두 개를 꺼낸다
    print(f"  {d['name']} 박스 크기 {x2 - x1}x{y2 - y1}, 신뢰도 {d['conf']}")
print("세그멘테이션 면적(픽셀 수):", int(seg_result[0]["mask"].sum()))   