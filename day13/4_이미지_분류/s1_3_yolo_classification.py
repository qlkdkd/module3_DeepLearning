from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")                                          # 분류 모델 (처음엔 내려받는다)
r = model("https://ultralytics.com/images/bus.jpg", verbose=False)[0]   # 예시 사진을 분류한다

print("top-1:", r.names[r.probs.top1], f"{float(r.probs.top1conf):.2f}")          # 1등 이름과 확률
for i, p in zip(r.probs.top5, r.probs.top5conf.cpu().numpy()):                    # 상위 5개를 차례로
    print(f"  {r.names[i]:15s} {p:.2f}")


r = model('images (1).jpg', verbose=False)[0]
print("top-1:", r.names[r.probs.top1], f"{float(r.probs.top1conf):.2f}")          # 1등 이름과 확률
for i, p in zip(r.probs.top5, r.probs.top5conf.cpu().numpy()):                    # 상위 5개를 차례로
    print(f"  {r.names[i]:15s} {p:.2f}")
