# [보완 1·3] 원본 데이터 조사
#  ① 14,514장(원본 검증 데이터) 대비 표본 3,000장의 촬영 방향 비율이 같은지
#  ② 원본 이미지가 정사각형인지 (256x256 리사이즈로 가로세로 비율이 바뀌었는지)
import collections
import io
from pathlib import Path
import random
import shutil
import zipfile
from IPython.display import display
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chisquare


def run_raw_data_audit(
    all_pairs,
    train_pairs,
    val_pairs,
    test_pairs,
    raw_zip_dir,
    save_dir,
    seed=42,
    run_raw_audit=True,      # True: 원본 Validation.zip을 풀어 조사 (처음 정제할 때와 같은 압축 해제라 시간·디스크 사용)
    clean_temp=True,         # 조사 후 임시 폴더 삭제
):
    """원본 14,514장 대비 표본 3,000장의 방향 비율 대표성(카이제곱 검정) 및 리사이즈 종횡비 왜곡 여부를 검증한다."""
    DIRS = ["front", "left", "right", "upper", "lower"]
    DIR_KO = {
        "front": "정면",
        "left": "좌측",
        "right": "우측",
        "upper": "상악",
        "lower": "하악",
    }

    d_of = lambda stem: stem.split("_")[0].lower()

    def _cnt(prs):
        return collections.Counter(d_of(p.stem) for p, _ in prs)

    # ---- (1) 표본 3,000장의 분할별 방향 분포 (원본 없이도 확인 가능) ----
    split_df = (
        pd.DataFrame(
            {
                "표본 3,000": _cnt(all_pairs),
                "Train": _cnt(train_pairs),
                "Val": _cnt(val_pairs),
                "Test": _cnt(test_pairs),
            }
        )
        .reindex(DIRS)
        .fillna(0)
        .astype(int)
    )
    split_df.index = [DIR_KO[d] for d in split_df.index]
    split_df.loc["합계"] = split_df.sum()
    print("===== 분할별 촬영 방향 장수 =====")
    display(split_df)
    print("===== 분할별 촬영 방향 비율(%) =====")
    display((split_df.iloc[:-1] / split_df.iloc[:-1].sum() * 100).round(2))

    # ---- (2) 원본 14,514장 대비 대표성 + 원본 해상도 ----
    outer_zip = Path(raw_zip_dir) / "Validation.zip"
    if not run_raw_audit:
        print("RUN_RAW_AUDIT=False: 원본 조사는 건너뜁니다.")
        return {"split_df": split_df}
    if not outer_zip.exists():
        print(
            f"원본 {outer_zip} 이 없어 조사를 건너뜁니다. Drive에 Validation.zip이 있어야 합니다."
        )
        return {"split_df": split_df}

    tmp = Path("/content/inner_zips_audit")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(outer_zip) as z:
        z.extractall(tmp)

    png_index = {}                                    # 파일명(stem) -> (zip 경로, zip 내부 경로)
    for zp in sorted(tmp.rglob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if name.lower().endswith(".png"):
                    png_index[Path(name).stem] = (zp, name)
    print(f"\n원본 PNG 개수: {len(png_index):,}장")

    pop = collections.Counter(d_of(s) for s in png_index)
    obs = np.array(
        [split_df.loc[DIR_KO[d], "표본 3,000"] for d in DIRS], dtype=float
    )
    pop_arr = np.array([pop.get(d, 0) for d in DIRS], dtype=float)
    expected = pop_arr / pop_arr.sum() * obs.sum()     # 원본 비율대로 3,000장을 뽑았을 때의 기대 장수
    chi2, pval = chisquare(f_obs=obs, f_exp=expected)

    rep_df = pd.DataFrame(
        {
            "원본 장수": pop_arr.astype(int),
            "원본 비율(%)": (pop_arr / pop_arr.sum() * 100).round(2),
            "표본 장수": obs.astype(int),
            "표본 비율(%)": (obs / obs.sum() * 100).round(2),
        },
        index=[DIR_KO[d] for d in DIRS],
    )
    print("\n===== 원본 vs 표본: 촬영 방향 비율 =====")
    display(rep_df)
    print(
        f"카이제곱 검정: chi2={chi2:.3f}, p={pval:.3f}  ->  "
        + (
            "방향 비율이 원본과 통계적으로 다르다는 증거 없음 (p>0.05)"
            if pval > 0.05
            else "방향 비율이 원본과 다름 (p<=0.05)"
        )
    )
    _out = Path(save_dir) / "comparison_results"
    _out.mkdir(parents=True, exist_ok=True)
    rep_df.to_csv(_out / "data_representativeness.csv", encoding="utf-8-sig")

    # 원본 해상도: 표본 중 300장의 가로x세로 (이미지 헤더만 읽음)
    rng = random.Random(seed)
    stems = [p.stem for p, _ in all_pairs if p.stem in png_index]
    chk = rng.sample(stems, min(300, len(stems)))
    handles, sizes = {}, []
    for s in chk:
        zp, name = png_index[s]
        zf = handles.setdefault(zp, zipfile.ZipFile(zp))
        with Image.open(io.BytesIO(zf.read(name))) as im:
            sizes.append((d_of(s), im.size))
    for zf in handles.values():
        zf.close()

    size_cnt = collections.Counter(sz for _, sz in sizes)
    print(f"\n===== 원본 해상도 (표본 {len(sizes)}장 확인, 가로x세로) =====")
    for (w, h), c in size_cnt.most_common(5):
        print(f"  {w}x{h}: {c}장  (가로/세로 = {w / h:.3f})")
    ratios = np.array([w / h for _, (w, h) in sizes])
    if np.allclose(ratios, 1.0):
        print(
            "\n결론: 원본이 모두 정사각형 -> 256x256 리사이즈에서 가로세로 비율 왜곡 없음"
        )
    else:
        (w, h), _ = size_cnt.most_common(1)[0]
        print(
            f"\n결론: 원본이 정사각형이 아님 (가로/세로 {ratios.min():.3f}~{ratios.max():.3f})."
        )
        print(
            f"      가장 흔한 {w}x{h}는 가로 x{256 / w:.3f}, 세로 x{256 / h:.3f}로 줄어 비율이 바뀜 "
            f"(왜곡 정도 = 세로배율/가로배율 = {(256 / h) / (256 / w):.3f})."
        )
        print(
            "      이미지와 정답 폴리곤에 같은 배율(scale_x, scale_y)을 적용해 IoU 계산은 일관되지만 형태는 늘어남 -> 한계로 명시하거나 레터박스로 재실험"
        )
    if clean_temp:
        shutil.rmtree(tmp)

    return {"split_df": split_df, "rep_df": rep_df, "chi2": chi2, "pval": pval}
