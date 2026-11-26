
from pathlib import Path
from collections import Counter

# 팀원에게 받은 공통 데이터셋 경로
ROOT = Path("team_data") / "치아 데이터 정제"

image_dir = ROOT / "images"
label_dir = ROOT / "labels"

# 이미지와 JSON 파일 목록
images = sorted(image_dir.glob("*.png"))
labels = sorted(label_dir.glob("*.json"))

print("이미지 개수:", len(images))
print("JSON 개수:", len(labels))

# 확장자를 제외한 파일명 비교
image_names = {p.stem for p in images}
label_names = {p.stem for p in labels}

missing_labels = image_names - label_names
missing_images = label_names - image_names

print("JSON이 없는 이미지:", len(missing_labels))
print("이미지가 없는 JSON:", len(missing_images))

# 정상적으로 연결된 이미지/JSON 쌍
pairs = [
    (image_path, label_dir / f"{image_path.stem}.json")
    for image_path in images
    if image_path.stem in label_names
]

print("정상 데이터 쌍:", len(pairs))

print("\n파일명 예시:")
for image_path, _ in pairs[:5]:
    print(" -", image_path.name)

if len(pairs) == 3000:
    print("\n데이터 검사 통과!")
else:
    print("\n주의: 데이터 개수를 확인하세요.")
