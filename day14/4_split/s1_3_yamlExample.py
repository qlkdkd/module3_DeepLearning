import os
import tempfile
import yaml

# 경로
root = os.path.join(r'C:\Users\Admin\Desktop\workspace\module3_DeepLearning\day14\4_split')

#root = os.path.join(tempfile.mkdtemp(), "dataset")          # 임시 폴더 안에 dataset 폴더
for kind in ["images", "labels"]:                            # 사진 폴더와 라벨 폴더
    for split in ["train", "val", "test"]:                   # 각각 아래에 세 분할
        os.makedirs(os.path.join(root, kind, split), exist_ok=True)


# data.yaml에 적을 내용 (사전)
config = {                                       
    "path": root,
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {0: "bolt", 1: "nut", 2: "washer"},
}


with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)   # 사전을 YAML 글자로 저장 (순서 유지)

with open(os.path.join(root, "data.yaml"), encoding="utf-8") as f:
    text = f.read()                                          # 저장된 파일을 글자 그대로 읽는다
print(text.replace(root, "<dataset 폴더>").strip())          # 경로는 PC마다 달라서 바꿔 보여 준다
loaded = yaml.safe_load(text)                                # YAML 글자를 다시 사전으로
print("종류 수:", len(loaded["names"]), " 이름:", list(loaded["names"].values()))