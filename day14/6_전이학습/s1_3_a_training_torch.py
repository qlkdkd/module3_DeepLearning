import numpy as np
import torch
import torch.nn as nn

def make_data(n, rng):                                     # 줄무늬 사진 n장과 정답(0: 세로, 1: 가로) - numpy 버전과 같은 데이터
    X, y = [], []
    for i in range(n):
        label = i % 2                                      # 세로, 가로를 번갈아
        img = rng.normal(128, 70, (32, 32)).astype(np.float32)   # 잡음이 많은 회색 바탕
        off = int(rng.integers(0, 3))                      # 줄 시작 위치를 조금씩 다르게
        if label == 0:
            img[:, off::4] += 60                           # 4칸마다 세로줄을 밝게
        else:
            img[off::4, :] += 60                           # 4칸마다 가로줄을 밝게
        X.append(np.clip(img, 0, 255))
        y.append(label)
    X = torch.tensor(np.array(X)).unsqueeze(1)             # (n, 1, 32, 32): 채널 축을 추가
    y = torch.tensor(y, dtype=torch.float32)
    return X, y

class Backbone(nn.Module):                                 # "이미 배운 앞쪽 층": 사진 한 장 -> 숫자 2개
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 3, padding=1, padding_mode="reflect", bias=False)
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        with torch.no_grad():                              # 미리 학습된 가중치를 불러온 것으로 생각
            self.conv.weight[0, 0] = sobel_x               # 가로 방향 변화량 (세로줄에서 큼)
            self.conv.weight[1, 0] = sobel_x.T             # 세로 방향 변화량 (가로줄에서 큼)

    def forward(self, x):
        return self.conv(x).abs().mean(dim=(2, 3)) / 100   # (n, 2, 32, 32) -> (n, 2)

def transfer_model():                                      # 전이학습: 앞쪽 층은 얼리고, 마지막 판단 층만 새로
    backbone = Backbone()
    for p in backbone.parameters():
        p.requires_grad = False                            # 앞쪽 층 고정 (학습 안 함)
    return nn.Sequential(backbone, nn.Linear(2, 1))        # 새 머리: 숫자 2개 -> 점수 1개

def scratch_model():                                       # 처음부터: 픽셀 1,024개를 그대로 판단 층에 넣는다
    return nn.Sequential(nn.Flatten(), nn.Linear(32 * 32, 1))

def train(model, X, y, lr, steps=1000):                    # 마지막 판단을 경사하강법으로 학습
    for p in model.parameters():
        if p.requires_grad:
            nn.init.zeros_(p)                              # 가중치 0에서 시작 (numpy 버전과 같게)
    params = [p for p in model.parameters() if p.requires_grad]   # 얼리지 않은 층만 옵티마이저에
    opt = torch.optim.SGD(params, lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()                       # 시그모이드 + 정답과의 차이(교차 엔트로피)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(X).squeeze(1), y)
        loss.backward()                                    # 기울기는 자동으로 계산
        opt.step()                                         # 정답과의 차이만큼 고친다
    return model

@torch.no_grad()
def accuracy(model, X, y):                                 # 맞힌 비율
    return ((model(X).squeeze(1) > 0).float() == y).float().mean().item()

rng = np.random.default_rng(0)
X_test, y_test = make_data(400, rng)                       # 시험 사진 400장
pixels = lambda X: X / 255 - 0.5                           # "처음부터" 방식의 입력 정규화
print("학습 사진 수 | 전이학습 방식 | 처음부터 방식")
for n in [4, 10, 40, 200, 1000]:
    X_tr, y_tr = make_data(n, rng)                         # 학습 사진 n장
    a1 = accuracy(train(transfer_model(), X_tr, y_tr, lr=0.5), X_test, y_test)
    a2 = accuracy(train(scratch_model(), pixels(X_tr), y_tr, lr=0.1), pixels(X_test), y_test)
    print(f"{n:>11d} | {a1:>12.1%} | {a2:>12.1%}")
# 학습 사진 수 | 전이학습 방식 | 처음부터 방식
#           4 |       100.0% |        58.7%
#          10 |       100.0% |        71.5%
#          40 |       100.0% |        73.3%
#         200 |       100.0% |        97.3%
#        1000 |       100.0% |        99.8%

# 실제 현장에서는 Backbone 대신 대용량 데이터로 미리 학습된 모델을 불러와 같은 방식으로 쓴다.
#   from torchvision import models
#   model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)   # ImageNet으로 학습된 가중치
#   for p in model.parameters(): p.requires_grad = False               # 앞쪽 층 고정
#   model.fc = nn.Linear(model.fc.in_features, 2)                      # 마지막 층만 새로 (클래스 2개)
#   opt = torch.optim.SGD(model.fc.parameters(), lr=0.01)              # 새 층만 학습
