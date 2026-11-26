
from pathlib import Path
import argparse
import csv
import time

import cv2
import numpy as np

from classical_model import (
    HSV_PARAMS,
    load_image,
    make_gt_mask,
    segment_teeth
)

# 공통 데이터 경로
ROOT = Path("team_data") / "치아 데이터 정제"
IMAGE_DIR = ROOT / "images"
LABEL_DIR = ROOT / "labels"

# 개선 전: 처음 검증했던 방향별 HSV + Watershed
BASELINE = {
    "front": (130, 160),
    "left": (130, 140),
    "right": (130, 140),
    "upper": (190, 140),
    "lower": (190, 140),
}

# 개선 후: 검증 데이터에서 선택한 설정
FINAL = {
    "front": {"s": 130, "v": 160, "method": "morph"},
    "left":  {"s": 130, "v": 140, "method": "watershed"},
    "right": {"s": 130, "v": 100, "method": "watershed"},
    "upper": {"s": 255, "v": 140, "method": "watershed"},
    "lower": {"s": 210, "v": 140, "method": "morph"},
}

# Upper에서만 CLAHE 명암 보정 사용
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


def apply_clahe(image):
    image = cv2.resize(image, (160, 160))

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    l = clahe.apply(l)

    return cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2BGR
    )


def calculate_metrics(pred, gt):
    p = pred > 0
    t = gt > 0

    intersection = np.count_nonzero(p & t)
    union = np.count_nonzero(p | t)
    total = np.count_nonzero(p) + np.count_nonzero(t)

    iou = intersection / union if union else 1.0
    dice = 2 * intersection / total if total else 1.0

    return float(iou), float(dice)


def predict(image, direction, improved):
    if improved:
        setting = FINAL[direction]
        HSV_PARAMS[direction] = (
            setting["s"],
            setting["v"]
        )

        if direction == "upper":
            image = apply_clahe(image)

        method = setting["method"]

    else:
        HSV_PARAMS[direction] = BASELINE[direction]
        method = "watershed"

    result = segment_teeth(
        image,
        direction,
        run_watershed=(method == "watershed")
    )

    return result[method]


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)

    if not ok:
        raise RuntimeError(f"이미지 저장 실패: {path}")

    encoded.tofile(str(path))


# 원본 / GT / 개선 전 / 개선 후
def make_panel(title, image):
    if image.ndim == 2:
        image = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )

    image = cv2.resize(image, (160, 160))

    panel = np.zeros((190, 160, 3), dtype=np.uint8)
    panel[30:190] = image

    cv2.putText(
        panel,
        title,
        (7, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1
    )

    return panel


def create_comparison(name):
    image = load_image(IMAGE_DIR / name)
    h, w = image.shape[:2]

    gt = make_gt_mask(
        LABEL_DIR / (Path(name).stem + ".json"),
        w, h
    )

    direction = Path(name).stem.split("_")[0]

    before = predict(image, direction, improved=False)
    after = predict(image, direction, improved=True)

    panels = [
        make_panel("Original", image),
        make_panel("GT", gt * 255),
        make_panel("Before", before),
        make_panel("After", after),
    ]

    return np.hstack(panels)


def main(split):
    names = (
        Path("splits") / f"{split}.txt"
    ).read_text(encoding="utf-8").splitlines()

    assert len(names) == 300, "데이터 분할을 확인하세요."

    output = Path("results") / split
    case_dir = output / "cases"

    case_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for index, name in enumerate(names, start=1):
        image = load_image(IMAGE_DIR / name)
        h, w = image.shape[:2]

        gt = make_gt_mask(
            LABEL_DIR / (Path(name).stem + ".json"),
            w, h
        )

        direction = Path(name).stem.split("_")[0]

        # 개선 전 처리 시간
        start = time.perf_counter()
        before = predict(image, direction, improved=False)
        before_ms = (time.perf_counter() - start) * 1000

        # 개선 후 처리 시간
        start = time.perf_counter()
        after = predict(image, direction, improved=True)
        after_ms = (time.perf_counter() - start) * 1000

        before_iou, before_dice = calculate_metrics(
            before, gt
        )

        after_iou, after_dice = calculate_metrics(
            after, gt
        )

        records.append({
            "filename": name,
            "direction": direction,
            "before_iou": before_iou,
            "before_dice": before_dice,
            "after_iou": after_iou,
            "after_dice": after_dice,
            "before_ms": before_ms,
            "after_ms": after_ms,
        })

        if index % 50 == 0:
            print(f"진행: {index}/300장")

    # 전체 평균 출력
    def mean(key, rows):
        return float(np.mean([r[key] for r in rows]))

    def summary(title, rows):
        print(f"\n[{title}] {len(rows)}장")
        print(f"개선 전 IoU:  {mean('before_iou', rows):.2%}")
        print(f"개선 후 IoU:  {mean('after_iou', rows):.2%}")
        print(f"개선 전 Dice: {mean('before_dice', rows):.2%}")
        print(f"개선 후 Dice: {mean('after_dice', rows):.2%}")
        print(f"개선 후 시간: {mean('after_ms', rows):.3f} ms")

    summary("전체 결과", records)

    for direction in [
        "front", "left", "right", "upper", "lower"
    ]:
        rows = [
            r for r in records
            if r["direction"] == direction
        ]
        summary(direction, rows)

    # CSV 저장
    csv_path = output / "results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    # 개선 후 IoU로 성공/실패 사례 선정
    ranked = sorted(
        records,
        key=lambda r: r["after_iou"],
        reverse=True
    )

    success = ranked[:3]
    failure = ranked[-3:][::-1]

    all_panels = []
    case_lines = []

    for category, rows in [
        ("success", success),
        ("failure", failure)
    ]:
        print(f"\n[{category}]")

        for row in rows:
            name = row["filename"]
            comparison = create_comparison(name)

            save_png(
                case_dir / f"{category}_{name}",
                comparison
            )

            all_panels.append(comparison)
            case_lines.append(
                f"{category}: {name} | IoU {row['after_iou']:.2%}"
            )

            print(
                name,
                f"IoU {row['after_iou']:.2%}"
            )

    save_png(
        case_dir / "all_cases.png",
        np.vstack(all_panels)
    )

    (output / "selected_cases.txt").write_text(
        "\n".join(case_lines),
        encoding="utf-8"
    )

    # 평가 요약 저장
    (output / "summary.txt").write_text(
        f"분할: {split}\n"
        f"이미지: {len(records)}장\n"
        f"개선 전 IoU: {mean('before_iou', records):.2%}\n"
        f"개선 후 IoU: {mean('after_iou', records):.2%}\n"
        f"개선 전 Dice: {mean('before_dice', records):.2%}\n"
        f"개선 후 Dice: {mean('after_dice', records):.2%}\n"
        f"개선 후 평균 처리 시간: {mean('after_ms', records):.3f} ms\n"
        f"학습 가능한 파라미터: 0개\n",
        encoding="utf-8"
    )

    print("\n평가 완료!")
    print("결과 폴더:", output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "split",
        choices=["val", "test"],
        help="val 또는 test"
    )

    args = parser.parse_args()
    main(args.split)
