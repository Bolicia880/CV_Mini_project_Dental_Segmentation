
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

IMAGE_SIZE = 160

# 지난 데이터의 검증 결과에서 선택했던 초기 설정
# 이번 데이터에서도 최적이라는 뜻은 아님
HSV_PARAMS = {
    "front": (130, 160),
    "left":  (130, 140),
    "right": (130, 140),
    "upper": (190, 140),
    "lower": (190, 140),
}


def load_image(path):
    # 한글 경로에서도 이미지 읽기
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")

    return image


def make_gt_mask(json_path, original_width, original_height):
    # U-Net 팀원의 코드와 동일한 방식으로 GT 생성
    with open(json_path, "r", encoding="utf-8-sig") as file:
        label_data = json.load(file)

    mask = Image.new(
        "L", (original_width, original_height), 0
    )
    draw = ImageDraw.Draw(mask)

    for tooth in label_data["tooth"]:
        points = tooth["segmentation"]

        polygon = [
            (round(x), round(y))
            for x, y in points
        ]

        if len(polygon) >= 3:
            draw.polygon(polygon, fill=1)

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST
    )

    return np.array(mask, dtype=np.uint8)


def segment_teeth(image, direction, run_watershed=True):
    # 1. 크기 통일
    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    # 2. BGR -> HSV
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    s_max, v_min = HSV_PARAMS[direction]

    lower = np.array([0, 0, v_min], dtype=np.uint8)
    upper = np.array([179, s_max, 255], dtype=np.uint8)

    # 3. HSV 임계값으로 치아 후보 영역 검출
    raw_mask = cv2.inRange(hsv, lower, upper)

    # 4. 모폴로지로 노이즈 제거 및 영역 정리
    kernel = np.ones((3, 3), np.uint8)

    morph_mask = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    morph_mask = cv2.morphologyEx(
        morph_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # 모폴로지만 사용하는 방향은 여기서 종료
    if not run_watershed:
        return {
            "image": resized,
            "hsv": raw_mask,
            "morph": morph_mask,
            "watershed": None
        }

    # 5. 거리 변환
    dist = cv2.distanceTransform(
        morph_mask,
        cv2.DIST_L2,
        5
    )

    # 6. 확실한 전경과 배경
    sure_bg = cv2.dilate(
        morph_mask,
        kernel,
        iterations=3
    )

    _, sure_fg = cv2.threshold(
        dist,
        0.25 * dist.max(),
        255,
        cv2.THRESH_BINARY
    )

    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 7. Watershed 마커
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown > 0] = 0

    # 8. Watershed 실행
    markers = cv2.watershed(resized.copy(), markers)

    watershed_mask = np.where(
        (markers > 1) & (morph_mask > 0),
        255,
        0
    ).astype(np.uint8)

    return {
        "image": resized,
        "hsv": raw_mask,
        "morph": morph_mask,
        "watershed": watershed_mask
    }
