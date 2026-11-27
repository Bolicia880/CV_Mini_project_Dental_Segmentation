
import zipfile
import json
import random
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm


def prepare_dataset(root_folder, out_folder,
                    target_size=256, sample_count=3000, seed=42):

    rng = random.Random(seed)

    root_folder = Path(root_folder)
    out_folder = Path(out_folder)

    img_out_dir = out_folder / "images"
    lbl_out_dir = out_folder / "labels"

    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. ZIP 파일 검색
    all_zips = sorted(root_folder.rglob("*.zip"))

    if not all_zips:
        raise FileNotFoundError("ZIP 파일을 찾을 수 없습니다.")

    png_index = {}
    json_entries = []

    # 2. PNG 및 JSON 인덱싱
    print("ZIP 파일 내부 목록 인덱싱 중...")

    for zp in all_zips:
        with zipfile.ZipFile(zp, "r") as z:
            for internal_path in sorted(z.namelist()):

                lower_p = internal_path.lower()
                stem = Path(internal_path).stem

                if lower_p.endswith(".png"):
                    if stem in png_index:
                        raise ValueError(f"중복 PNG 파일명: {stem}")

                    png_index[stem] = (zp, internal_path)

                elif lower_p.endswith(".json"):
                    json_entries.append((zp, internal_path))

    # 3. PNG와 JSON 매칭
    matched_pairs = []
    matched_stems = set()

    for lbl_zp, lbl_internal in json_entries:

        stem = Path(lbl_internal).stem

        if stem in png_index:

            if stem in matched_stems:
                raise ValueError(f"중복 JSON 파일명: {stem}")

            img_zp, img_internal = png_index[stem]

            matched_pairs.append(
                (img_zp, img_internal, lbl_zp, lbl_internal)
            )

            matched_stems.add(stem)

    print(f"1:1 매칭 완료 쌍: {len(matched_pairs)}개")

    rng.shuffle(matched_pairs)

    # 4. 데이터 정제
    saved_count = 0
    skipped_count = 0
    zip_handles = {}

    try:
        for zp in all_zips:
            zip_handles[zp] = zipfile.ZipFile(zp, "r")

        with tqdm(total=sample_count,
                  desc="데이터 정제 진행 중") as pbar:

            for img_zp, img_internal, lbl_zp, lbl_internal in matched_pairs:

                if saved_count >= sample_count:
                    break

                try:
                    # JSON 읽기
                    raw_json = zip_handles[lbl_zp].read(
                        lbl_internal
                    ).decode("utf-8-sig")

                    data = json.loads(raw_json)

                    if not data.get("tooth"):
                        skipped_count += 1
                        continue

                    # PNG 읽기
                    img_bytes = zip_handles[img_zp].read(
                        img_internal
                    )

                    img_arr = np.frombuffer(
                        img_bytes, dtype=np.uint8
                    )

                    img = cv2.imdecode(
                        img_arr, cv2.IMREAD_COLOR
                    )

                    if img is None:
                        skipped_count += 1
                        continue

                    # 원본 이미지 크기 및 변환 비율
                    orig_h, orig_w = img.shape[:2]

                    scale_x = target_size / orig_w
                    scale_y = target_size / orig_h

                    # 이미지 리사이징
                    img_resized = cv2.resize(
                        img,
                        (target_size, target_size),
                        interpolation=cv2.INTER_AREA
                    )

                    # JSON 폴리곤 좌표 스케일링
                    for tooth_obj in data["tooth"]:

                        polygon = tooth_obj["segmentation"]

                        if len(polygon) < 3:
                            raise ValueError("유효하지 않은 폴리곤")

                        tooth_obj["segmentation"] = [
                            [
                                round(pt[0] * scale_x, 2),
                                round(pt[1] * scale_y, 2)
                            ]
                            for pt in polygon
                        ]

                    stem = Path(img_internal).stem

                    # PNG 저장
                    success, encoded = cv2.imencode(
                        ".png", img_resized
                    )

                    if not success:
                        skipped_count += 1
                        continue

                    encoded.tofile(
                        str(img_out_dir / f"{stem}.png")
                    )

                    # JSON 저장
                    data["image_filepath"] = f"images/{stem}.png"

                    with open(
                        lbl_out_dir / f"{stem}.json",
                        "w",
                        encoding="utf-8"
                    ) as f:
                        json.dump(
                            data, f,
                            ensure_ascii=False,
                            indent=2
                        )

                    saved_count += 1
                    pbar.update(1)

                except (ValueError, KeyError, TypeError,
                        IndexError, cv2.error, zipfile.BadZipFile):
                    skipped_count += 1
                    continue

    finally:
        for z in zip_handles.values():
            z.close()

    print("\n데이터 정제 완료!")
    print(f"저장된 데이터: {saved_count}쌍")
    print(f"제외된 데이터: {skipped_count}쌍")
    print(f"저장 경로: {out_folder}")

    if saved_count < sample_count:
        print("주의: 목표 데이터 개수를 충족하지 못했습니다.")

    return saved_count
