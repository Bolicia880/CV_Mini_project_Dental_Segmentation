# ============ [고전 기법 개선 ① 함수 정의] ============================================================ #
# 원인: classical_model.segment_teeth 는 "채도(S) ≤ 기준 & 밝기(V) ≥ 기준"이면 치아로 판정한다.
#       잇몸·혀·입술·개구기도 채도가 낮고 밝은 부분이 있어 치아로 오분류된다.
# 1차) 비치아 제거 후처리 : 규칙 1) 개구기·피부(가장자리에 붙은 크고 매끈한 덩어리)  규칙 2) 잇몸·혀(LAB의 a*-b* 붉은기)
# 2차) HSV 기준 완화(방향별, 치아를 더 확보) + GrabCut 경계 보정(선택). 설정값은 ② 셀에서 검증 데이터로 고른다.
import itertools
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display


def refine_classical_mask(
    img_rgb,
    mask,
    use_red=True,
    sep_min=8.0,
    use_L=1.0,
    use_border=True,
    min_frac=0.04,
    sol_min=0.90,
    grad_max=22.0,
    open_k=3,
    min_area=60,
    keep_min=0.25,
):
    """고전 기법 마스크에서 치아가 아닌 영역(잇몸·혀·입술·개구기·피부)을 제거하는 후처리."""
    m = (mask > 0).astype(np.uint8)
    H, W = m.shape
    if m.sum() < 200:
        return m
    m_in = m.copy()                      # 안전장치용: 후처리가 마스크를 거의 다 지우면(잘못된 판단) 입력을 그대로 쓴다
    if img_rgb.shape[:2] != m.shape:
        img_rgb = cv2.resize(img_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))

    # 규칙 1) 개구기·피부: 이미지 가장자리에 붙은, 크고(면적) 매끈하고(solidity) 질감 없는(gradient) 덩어리 제거
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.sqrt(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < min_area:
            continue
        comp = lbl == i
        if use_border and area >= min_frac * H * W and (
            x == 0 or y == 0 or x + w >= W - 1 or y + h >= H - 1
        ):
            cnts, _ = cv2.findContours(
                comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            hull_area = max(
                cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))), 1
            )
            solidity = area / hull_area
            er = cv2.erode(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            tex = g[er].mean() if er.sum() > 20 else g[comp].mean()
            if solidity >= sol_min and tex <= grad_max:
                continue                 # 개구기·피부로 판단 → 제거
        out[comp] = 1
    if out.sum() >= keep_min * m.sum():   # 규칙 1이 마스크의 대부분을 지우면 오판으로 보고 적용하지 않는다
        m = out
    if m.sum() < 200:
        return m_in

    # 규칙 2) 붉은기-노란기(a*-b*) 차이: 치아는 낮고 잇몸/혀/입술은 높다 → 이미지마다 Otsu로 나눔
    if use_red:
        lab = cv2.cvtColor(
            cv2.GaussianBlur(img_bgr, (0, 0), 1.5), cv2.COLOR_BGR2LAB
        ).astype(np.float32)
        d = lab[..., 1] - lab[..., 2]
        d = d - use_L * (lab[..., 0] - lab[..., 0][m > 0].mean()) / 10.0
        vals = d[m > 0]
        lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
        v8 = np.clip((vals - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
        t8, _ = cv2.threshold(
            v8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        t = lo + t8 / 255.0 * (hi - lo)
        a, b = vals[vals <= t], vals[vals > t]
        if len(a) and len(b) and (b.mean() - a.mean()) >= sep_min:   # 두 집단이 뚜렷할 때만 적용
            m2 = ((d <= t) & (m > 0)).astype(np.uint8)
            if m2.sum() >= keep_min * m.sum():                      # 대부분이 지워지면 적용하지 않는다
                m = m2

    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if m.sum() < keep_min * m_in.sum():
        return m_in                                                  # 최종 안전장치: 결과가 비정상적으로 작으면 입력 유지
    return m


def classical_predict_off(
    img_rgb,
    meta,
    classical_model,
    classical_final,
    apply_clahe_fn,
    ds=0,
    dv=0,
):
    """기존 classical_predict와 같은 함수에 S 상한을 ds만큼 올리고, V 하한을 dv만큼 내려 평가한다(ds≥0, dv≤0이 완화)."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    direction = meta["stem"].split("_")[0].lower()
    setting = classical_final.get(direction, classical_final["front"])
    classical_model.HSV_PARAMS[direction] = (
        int(np.clip(setting["s"] + ds, 0, 255)),
        int(np.clip(setting["v"] + dv, 0, 255)),
    )
    if direction == "upper":
        img_bgr = apply_clahe_fn(img_bgr)
    result = classical_model.segment_teeth(
        img_bgr, direction, run_watershed=(setting["method"] == "watershed")
    )
    return (result[setting["method"]] > 0).astype(np.uint8)


def grabcut_refine(img_rgb, mask, iters=3, er=5, di=9):
    """마스크를 초기값으로 GrabCut 실행: 안쪽(침식)은 확실한 치아, 바깥(팽창 밖)은 확실한 배경, 그 사이는 색으로 판단."""
    m = (mask > 0).astype(np.uint8)
    if m.sum() < 300:
        return m
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
    gc[
        cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (di, di))) > 0
    ] = cv2.GC_PR_BGD
    gc[m > 0] = cv2.GC_PR_FGD
    gc[
        cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er, er))) > 0
    ] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(img_bgr, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m                                      # 전경/배경 샘플이 부족하면 원래 마스크 유지
    return ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)


def pipeline(
    img_rgb,
    meta,
    best_off,
    best_cfg,
    classical_model,
    classical_final,
    apply_clahe_fn,
    gc_params=None,
):
    """기존 분할(방향별 HSV 완화) → 비치아 제거 후처리 → (선택) GrabCut. best_off, best_cfg는 ② 함수에서 정해진다."""
    d = meta["stem"].split("_")[0].lower()
    ds, dv = best_off.get(d, (0, 0))
    raw_pred = classical_predict_off(
        img_rgb,
        meta,
        classical_model=classical_model,
        classical_final=classical_final,
        apply_clahe_fn=apply_clahe_fn,
        ds=ds,
        dv=dv,
    )
    m = refine_classical_mask(img_rgb, raw_pred, **best_cfg)
    if gc_params is not None:
        m = grabcut_refine(img_rgb, m, er=gc_params[0], di=gc_params[1])
    return m


# ============ [고전 기법 개선 ② 검증 데이터로 설정값 탐색] (검증 데이터만 사용, 몇 분 걸림) ================ #
def tune_classical_after(
    val_pairs,
    load_gt_mask_fn,
    calc_metrics_fn,
    base_predict_fn,
    classical_model,
    classical_final,
    apply_clahe_fn,
):
    """검증 데이터(val_pairs)로 1차 후처리, 2차 HSV 완화 폭, GrabCut 설정값을 탐색한다."""
    print("고전 기법 개선 함수 정의 완료")
    DIRS = ["front", "left", "right", "upper", "lower"]
    val_by_dir = {d: [] for d in DIRS}
    for img_p, lbl_p in val_pairs:
        img_rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        gt, meta = load_gt_mask_fn(lbl_p)
        meta["stem"] = img_p.stem
        val_by_dir[img_p.stem.split("_")[0].lower()].append((img_rgb, gt, meta))
    all_val = [it for d in DIRS for it in val_by_dir[d]]

    def mean_iou(preds_and_gts):
        return float(np.mean([calc_metrics_fn(p, g)[0] for p, g in preds_and_gts]))

    # 1) 1차 후처리 설정: 기존 분할 결과 위에서 붉은기 분리 강도(sep_min)와 개구기 규칙 사용 여부 비교
    base_masks = [base_predict_fn(im, meta) for im, gt, meta in all_val]
    base_val = mean_iou([(p, gt) for p, (im, gt, meta) in zip(base_masks, all_val)])
    print(f"[검증] 기존 IoU: {base_val:.4f}")

    cfg_opts = []
    for sep, border in itertools.product((8.0, 10.0, 12.0), (False, True)):
        cfg_opts.append(
            dict(
                use_red=True,
                sep_min=sep,
                use_border=border,
                min_frac=0.03,
                sol_min=0.85,
                grad_max=22.0,
            )
        )
    cfg_opts.append(
        dict(
            use_red=False,
            use_border=True,
            min_frac=0.03,
            sol_min=0.85,
            grad_max=22.0,
        )
    )   # 개구기 규칙만
    cfg_scores = [
        (
            mean_iou(
                [
                    (refine_classical_mask(im, p, **c), gt)
                    for p, (im, gt, meta) in zip(base_masks, all_val)
                ]
            ),
            c,
        )
        for c in cfg_opts
    ]
    cfg_scores.sort(key=lambda x: -x[0])
    best_cfg = cfg_scores[0][1]
    for sc, c in cfg_scores[:3]:
        print(f"  IoU {sc:.4f} (+{sc - base_val:.4f}) | {c}")
    rule_red = max(s for s, c in cfg_scores if c["use_red"] and not c["use_border"])
    rule_border = max(s for s, c in cfg_scores if not c["use_red"])
    print(
        f"[검증] 잇몸·혀 규칙만 {rule_red:.4f} / 개구기·피부 규칙만 {rule_border:.4f} / 둘 다(선택) {cfg_scores[0][0]:.4f}"
    )

    # 2) 방향별 HSV 완화 폭(ds: 채도 상한 +, dv: 밝기 하한 -) 탐색 : 후처리까지 적용한 IoU로 비교
    DS_OPTS, DV_OPTS = (0, 25, 50, 75), (0, -20, -40, -60)
    best_off = {}
    print(
        f"\n{'방향':6s} {'(0,0)=1차':>10s} {'선택(ds,dv)':>14s} {'선택 IoU':>9s} {'증가':>7s}"
    )
    for d in DIRS:
        items = val_by_dir[d]
        if not items:
            best_off[d] = (0, 0)
            continue
        scores = {
            (ds, dv): mean_iou(
                [
                    (
                        refine_classical_mask(
                            im,
                            classical_predict_off(
                                im,
                                meta,
                                classical_model=classical_model,
                                classical_final=classical_final,
                                apply_clahe_fn=apply_clahe_fn,
                                ds=ds,
                                dv=dv,
                            ),
                            **best_cfg,
                        ),
                        gt,
                    )
                    for im, gt, meta in items
                ]
            )
            for ds, dv in itertools.product(DS_OPTS, DV_OPTS)
        }
        (ds, dv), sc = max(scores.items(), key=lambda kv: kv[1])
        if sc - scores[(0, 0)] < 0.002:                   # 개선이 미미하면 기본값 유지
            (ds, dv), sc = (0, 0), scores[(0, 0)]
        best_off[d] = (ds, dv)
        print(
            f"{d:6s} {scores[(0, 0)]:10.4f} {str((ds, dv)):>14s} {sc:9.4f} {sc - scores[(0, 0)]:+7.4f}"
        )

    # 3) GrabCut 사용 여부/설정 비교
    gc_opts = {
        "GrabCut 없음": None,
        "GrabCut (침식5/팽창9)": (5, 9),
        "GrabCut (침식7/팽창13)": (7, 13),
    }
    gc_scores = {
        n: mean_iou(
            [
                (
                    pipeline(
                        im,
                        meta,
                        best_off=best_off,
                        best_cfg=best_cfg,
                        classical_model=classical_model,
                        classical_final=classical_final,
                        apply_clahe_fn=apply_clahe_fn,
                        gc_params=o,
                    ),
                    gt,
                )
                for im, gt, meta in all_val
            ]
        )
        for n, o in gc_opts.items()
    }
    for n, s in gc_scores.items():
        print(f"[검증] {n:24s} IoU {s:.4f}")
    gc_params = gc_opts[max(gc_scores, key=gc_scores.get)]
    print(f"\n선택: 1차 설정 {best_cfg}\n      HSV 완화 {best_off} / GrabCut {gc_params}")

    return {"best_cfg": best_cfg, "best_off": best_off, "gc_params": gc_params}


# ============ [고전 기법 개선 ③ 테스트 300장에 한 번만 적용 → Before/After 표·그림] ====================== #
def run_classical_after_experiment(
    test_pairs,
    save_dir,
    results_summary,
    evaluate_model_fn,
    load_gt_mask_fn,
    calc_metrics_fn,
    base_predict_fn,
    classical_model,
    classical_final,
    apply_clahe_fn,
    tuned_params,
):
    """테스트 300장에 1·2차 개선 파이프라인을 적용하고 Before/After 표와 그래프를 저장·출력한다."""
    DIRS = ["front", "left", "right", "upper", "lower"]
    best_cfg = tuned_params["best_cfg"]
    best_off = tuned_params["best_off"]
    gc_params = tuned_params["gc_params"]

    def classical_predict_refined(img_rgb, meta):             # 1차: 비치아 제거 후처리만
        return refine_classical_mask(
            img_rgb, base_predict_fn(img_rgb, meta), **best_cfg
        )

    def classical_predict_v2(img_rgb, meta):                  # 2차: + HSV 완화 + (선택) GrabCut
        return pipeline(
            img_rgb,
            meta,
            best_off=best_off,
            best_cfg=best_cfg,
            classical_model=classical_model,
            classical_final=classical_final,
            apply_clahe_fn=apply_clahe_fn,
            gc_params=gc_params,
        )

    refined_row = evaluate_model_fn(
        model_name="Classical Refined",
        predict_fn=classical_predict_refined,
        test_pairs=test_pairs,
        show_cases=False,
    )

    v2_row = evaluate_model_fn(
        model_name="Classical Refined v2",
        predict_fn=classical_predict_v2,
        test_pairs=test_pairs,
        show_cases=False,
    )
    results_summary[:] = [
        r
        for r in results_summary
        if r.get("Model") not in ("Classical Refined", "Classical Refined v2")
    ]
    before = next(
        r for r in results_summary if r["Model"] == "Classical (HSV+Watershed)"
    )

    stage_df = pd.DataFrame(
        [
            {
                "단계": "Before (기존)",
                "IoU": before["Mean IoU"],
                "Dice": before["Mean Dice"],
                "ms/img": before["Inference (ms/img)"],
            },
            {
                "단계": "1차: 비치아 제거 후처리",
                "IoU": refined_row["Mean IoU"],
                "Dice": refined_row["Mean Dice"],
                "ms/img": refined_row["Inference (ms/img)"],
            },
            {
                "단계": "After (2차: +HSV 완화 +GrabCut)",
                "IoU": v2_row["Mean IoU"],
                "Dice": v2_row["Mean Dice"],
                "ms/img": v2_row["Inference (ms/img)"],
            },
        ]
    )
    print("\n===== 단계별 Before → After (테스트 300장) =====")
    display(stage_df)

    # 이미지별 Before/After 기록 (방향별 표, 사례 그림에 사용)
    def load_case(img_p, lbl_p):
        img_rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        gt, meta = load_gt_mask_fn(lbl_p)
        meta["stem"] = img_p.stem
        return img_rgb, gt, meta

    records = []
    for img_p, lbl_p in test_pairs:
        img_rgb, gt, meta = load_case(img_p, lbl_p)
        b = base_predict_fn(img_rgb, meta)
        a = classical_predict_v2(img_rgb, meta)
        ib, db = calc_metrics_fn(b, gt)
        ia, da = calc_metrics_fn(a, gt)
        records.append(
            dict(
                stem=img_p.stem,
                dir=img_p.stem.split("_")[0].lower(),
                img=img_rgb,
                gt=gt,
                before=b,
                after=a,
                iou_b=ib,
                iou_a=ia,
                dice_b=db,
                dice_a=da,
            )
        )

    comparison_dir = Path(save_dir) / "comparison_results"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    # 방향별 Before/After 표
    rows = []
    for d in DIRS + ["전체"]:
        rs = records if d == "전체" else [r for r in records if r["dir"] == d]
        rows.append(
            {
                "방향": d,
                "장수": len(rs),
                "IoU Before": np.mean([r["iou_b"] for r in rs]),
                "IoU After": np.mean([r["iou_a"] for r in rs]),
                "Dice Before": np.mean([r["dice_b"] for r in rs]),
                "Dice After": np.mean([r["dice_a"] for r in rs]),
            }
        )
    dir_df = pd.DataFrame(rows)
    dir_df["IoU 증가"] = dir_df["IoU After"] - dir_df["IoU Before"]
    dir_df = dir_df.round(4)
    print("\n===== 방향별 Before / After =====")
    display(dir_df)
    dir_df.to_csv(
        comparison_dir / "classical_before_after_direction.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 방향별 IoU Before/After 막대 그래프
    x = np.arange(len(dir_df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w / 2, dir_df["IoU Before"], w, label="Before", color="#9AA5A0")
    b2 = ax.bar(x + w / 2, dir_df["IoU After"], w, label="After", color="#2F5D50")
    ax.set_xticks(x)
    ax.set_xticklabels(dir_df["방향"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean IoU")
    ax.set_title("Classical: 방향별 IoU Before / After")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
    plt.tight_layout()
    fig.savefig(
        comparison_dir / "classical_before_after_direction.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.show()

    # 사례 그림 (원본 / 정답 / Before / After, 이미지별 IoU 표기)
    def show_before_after(recs, title, fname):
        fig, axes = plt.subplots(len(recs), 4, figsize=(12, 3.1 * len(recs)))
        axes = np.atleast_2d(axes)
        for i, r in enumerate(recs):
            axes[i, 0].imshow(r["img"])
            axes[i, 0].set_title(f"Case {i + 1}: {r['stem']} (Original)", fontsize=10)

            axes[i, 1].imshow(r["gt"], cmap="gray", vmin=0, vmax=1)
            axes[i, 1].set_title("Ground Truth", fontsize=10)

            axes[i, 2].imshow(r["before"], cmap="gray", vmin=0, vmax=1)
            axes[i, 2].set_title(
                f"Before IoU: {r['iou_b']:.4f} / Dice: {r['dice_b']:.4f}", fontsize=10
            )

            axes[i, 3].imshow(r["after"], cmap="gray", vmin=0, vmax=1)
            axes[i, 3].set_title(
                f"After IoU: {r['iou_a']:.4f} / Dice: {r['dice_a']:.4f}",
                fontsize=10,
                color="#2F5D50",
            )
            for ax in axes[i]:
                ax.axis("off")

        plt.suptitle(title, fontsize=13)
        plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.0)
        fig.savefig(comparison_dir / fname, dpi=150, bbox_inches="tight")
        plt.show()

    by_stem = {r["stem"]: r for r in records}
    fail_recs = [
        by_stem[s]
        for s in ("right_19535", "lower_40690", "upper_29501")
        if s in by_stem
    ]
    if fail_recs:
        show_before_after(
            fail_recs,
            "Classical 실패 사례 Before / After",
            "classical_before_after_failure_cases.png",
        )

    ranked = sorted(records, key=lambda r: r["iou_a"] - r["iou_b"], reverse=True)
    show_before_after(
        ranked[:3], "가장 많이 좋아진 사례 3장", "classical_before_after_best_gain.png"
    )
    worse = [r for r in ranked[::-1] if r["iou_a"] < r["iou_b"]][:3]
    if worse:
        show_before_after(
            worse,
            "오히려 나빠진 사례 (한계 분석용)",
            "classical_before_after_regressions.png",
        )
    print(
        f"IoU가 좋아진 사진 {sum(r['iou_a'] > r['iou_b'] for r in records)}장 / 나빠진 사진 {sum(r['iou_a'] < r['iou_b'] for r in records)}장 (전체 {len(records)}장)"
    )

    return {"stage_df": stage_df, "dir_df": dir_df, "records": records}
