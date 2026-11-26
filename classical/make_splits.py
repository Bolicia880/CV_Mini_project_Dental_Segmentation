
from pathlib import Path
import random
from collections import Counter

ROOT = Path("team_data") / "치아 데이터 정제"
IMAGE_DIR = ROOT / "images"
LABEL_DIR = ROOT / "labels"
SPLIT_DIR = Path("splits")
SPLIT_DIR.mkdir(exist_ok=True)

# U-Net 팀원 코드와 동일한 방식으로 이미지 정렬
pairs = []
for image_path in sorted(IMAGE_DIR.glob("*.png")):
    label_path = LABEL_DIR / f"{image_path.stem}.json"

    if label_path.is_file():
        pairs.append((image_path, label_path))

assert len(pairs) == 3000, "데이터가 3000장이 아닙니다."

# U-Net 팀원과 동일한 랜덤 시드
random.Random(1).shuffle(pairs)

# 8:1:1 분할
total = len(pairs)
train_end = int(total * 0.8)
val_end = int(total * 0.9)

splits = {
    "train": pairs[:train_end],
    "val": pairs[train_end:val_end],
    "test": pairs[val_end:]
}

# 파일명 목록 저장
for split_name, split_pairs in splits.items():
    names = [image_path.name for image_path, _ in split_pairs]

    output_path = SPLIT_DIR / f"{split_name}.txt"
    output_path.write_text(
        "\n".join(names) + "\n",
        encoding="utf-8"
    )

    print(f"{split_name}: {len(names)}장")

# 중복 검사
all_names = [
    image_path.name
    for split_pairs in splits.values()
    for image_path, _ in split_pairs
]

assert len(all_names) == len(set(all_names)), "분할 간 중복 발견!"

print("\n방향별 분포")
for split_name, split_pairs in splits.items():
    counts = Counter(
        image_path.stem.split("_")[0]
        for image_path, _ in split_pairs
    )
    print(split_name, dict(sorted(counts.items())))

print("\n분할 파일 저장 완료!")
print("저장 위치:", SPLIT_DIR.resolve())
