import cv2
import numpy as np
from ultralytics import YOLO

origin = "20261114_203821.jpg"
model = YOLO("yolo11n-seg.pt")                                           # 세그멘테이션 모델 (처음엔 내려받는다)
r = model(origin , verbose=False)[0]    # 예시 사진에서 찾는다
h, w = r.orig_shape                                                      # 원래 사진 세로, 가로 크기

cls = r.boxes.cls.cpu().numpy().astype(int)                              # 종류 번호
conf = r.boxes.conf.cpu().numpy()                                        # 신뢰도
for poly, c, p in zip(r.masks.xy, cls, conf):                            # 물체마다 (다각형, 번호, 신뢰도)
    mask = np.zeros((h, w), dtype=np.uint8)                              # 원래 크기 빈 마스크
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)                     # 다각형 안을 칠한다 (정수로 바꿔서)
    print(f"{r.names[c]:8s} 신뢰도 {p:.2f}  마스크 넓이 {np.count_nonzero(mask):7d}px  윤곽 점 {len(poly)}개")
cv2.imwrite(f"segmented_{origin}", r.plot())                                     # 마스크를 칠한 사진을 저장
print("bus_seg.jpg 저장")

cv2.imshow('bus_seg', r.plot())
cv2.waitKey(); cv2.destroyAllWindows()