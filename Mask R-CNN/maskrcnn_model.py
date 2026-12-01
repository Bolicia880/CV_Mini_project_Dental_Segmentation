import csv
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import masks_to_boxes

## ==================== 데이터 처리 ==================== ##
# JSON 폴리곤 좌표를 s x s 크기 cv2.fillPoly용 배열로 변환 #
def _polygon_to_points(seg, w: int, h: int, s: int):
    # 제외 : 좌표 빈 경우, 변환할 수 없는 형식일 경우, NaN/Inf가 있거나, [x,y] 형태가 아닐 경우, 점이 3개 미만일 경우
    if not seg:
        return None
    try:
        arr = np.asarray(seg, dtype=np.float32)   # 숫자 배열로 변환
    except (ValueError, TypeError):
        return None
    if not np.isfinite(arr).all() or arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        return None

    arr[:, 0] *= s / w      # x : 원본 폭 -> s 기준
    arr[:, 1] *= s / h      # y : 원본 높이 -> s 기준

    arr = np.clip(np.round(arr), 0, s - 1).astype(np.int32)   # 반올림 후 이미지 범위로 제한
    return arr.reshape(-1, 1, 2)  # (점 개수, 1, 2) 형태


# 치아 개별 인스턴스(masks, boxes, labels) 반환 데이터셋 #
class ToothInstanceDataset(Dataset):
    def __init__(self, items, img_size: int, train: bool, min_instance_pixels: int):
        self.items = items                              # (이미지 경로, 라벨 경로) 목록
        self.img_size = img_size                        # resize 크기
        self.train = train                              # True -> 증강 적용
        self.min_instance_pixels = min_instance_pixels  # 해당 픽셀 수 이하 치아는 제외

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_p, mask_p = self.items[idx] # idx번째 이미지와 라벨 경로
        img = cv2.imread(str(img_p))

        if img is None:
            raise ValueError(f"이미지를 읽을 수 없습니다: {img_p}")

        h, w = img.shape[:2]  # 원본 크기(좌표 변환용)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB
        s = self.img_size

        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR) # s*s로 resize

        with open(mask_p, "r", encoding="utf-8-sig") as f:  # JSON 읽기
            meta = json.load(f)

        instances = []  # 치아 마스크 목록
        for tooth_info in meta.get("tooth", []):  # 치아 하나씩 처리
            pts = _polygon_to_points(tooth_info.get("segmentation"), w, h, s)
            if pts is None: # 잘못된 폴리곤 스킵
                continue

            inst_m = np.zeros((s, s), dtype=np.uint8) # 빈 마스크
            cv2.fillPoly(inst_m, [pts], 1)  # 폴리곤 내부를 1로 채움

            if inst_m.sum() > self.min_instance_pixels: # 너무 작은 치아 제외
                instances.append(inst_m)

        if self.train:  # 학습 시 증강
            if random.random() < 0.5: # 50% 확률로 좌우 반전
                img = img[:, ::-1]
                instances = [inst[:, ::-1] for inst in instances]

            img = np.clip(  # 대비와 밝기를 무작위로 변경 : 대비(0.8~1.2) | 밝기(-20~20)
                img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20),
                0,
                255,
            )

            img = np.ascontiguousarray(img)   # 텐서 변환을 위해 연속 메모리로 정리
            instances = [np.ascontiguousarray(inst) for inst in instances]

        # 0 ~ 1 범위로 정규화, (H, W, C) -> (C, H, W)
        image = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)

        if len(instances) > 0:
            masks = torch.from_numpy(np.stack(instances)).to(dtype=torch.uint8)   # (치아 수, H, W)
            boxes = masks_to_boxes(masks).float()
            boxes[:, 2:] += 1
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, s)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, s)
        else: # 치아가 없으면 빈 텐서
            masks = torch.zeros((0, s, s), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)

        target = {
            "boxes": boxes,                                           # 경계 박스
            "labels": torch.ones((len(masks),), dtype=torch.int64),   # 클래스 1 = 치아
            "masks": masks,                                           # 치아별 마스크
            "image_id": torch.tensor(idx),                            # 이미지 번호
        }
        return image, target

# 이미지별 객체 수가 다른 배치를 튜플로 묶음 #
def maskrcnn_collate_fn(batch):
    return tuple(zip(*batch))   #(이미지들, 정답들)


## ==================== 모델 생성 ==================== ##
# ResNet50-FPN 기반 Mask R-CNN 생성 #
def build_maskrcnn(
    img_size: int,              # 모델 입력 크기
    num_classes: int ,          # 모델 클래스 수
    scratch: bool,              # 사전학습 : True면 없이 생성
    anchor_sizes=None,          # 앵커 크기 5개(None면 기본 값)
    box_nms_thr: float = 0.5,   # 겹치는 박스 제거 기준
):
    kwargs = dict(
        min_size=img_size,
        max_size=img_size,
        box_detections_per_img=50,  # 이미지당 최대 검출 수
        box_nms_thresh=box_nms_thr,
    )
    if scratch: # 처음부터 학습
        model = maskrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, trainable_backbone_layers=5, **kwargs
        )
    else:       # 사전학습 사용
        model = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT, trainable_backbone_layers=3, **kwargs
        )

    if anchor_sizes is not None:  # 앵커 크기를 직접 적용한 경우
        assert len(anchor_sizes) == 5, "FPN 출력이 5개 층이므로 anchor_sizes도 5개여야 합니다."
        sizes = tuple((int(a),) for a in anchor_sizes)  # 층마다 크기 하나씩
        # 가로세로 비율 0.5, 1.0, 2.0의 앵커 생성
        model.rpn.anchor_generator = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))

    in_feat = model.roi_heads.box_predictor.cls_score.in_features               # 분류층 입력 크기
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)     # 분류 박스 출력부 교체
    in_ch = model.roi_heads.mask_predictor.conv5_mask.in_channels               # 마스크층 입력 채널
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_ch, 256, num_classes) # 마스크 출력부 교체

    return model


## ==================== 학습 보조 함수 ==================== ##
# GPU/CPU로 이동 #
def _to_device(images, targets, device):
    images = [i.to(device) for i in images] # 이미지를 GPU/CPU로 이동
    targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets] # 정답도 이동
    return images, targets

# 검증 중에 BatchNorm 통계가 갱신되지 않도록 고정 #
def _set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()

def _train_one_epoch(model, loader, optimizer, scaler, device, use_amp, warmup_iters: int=0):
    model.train() # 학습 모드
    warmup_sched = None

    if warmup_iters > 0:  # 학습률을 0.001배에서 서서히 올림
        n = min(warmup_iters, len(loader) - 1)  # 배치 수보다 길지 않게 제한
        if n > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, total_iters=n)

    total, n_img = 0.0, 0   # 손실합, 이미지 수
    for images, targets in loader:  # 배치 반복
        images, targets = _to_device(images, targets, device)
        with torch.autocast(device_type=device.type, enabled=use_amp):  # 혼합 정밀도
            loss = sum(model(images, targets).values())   # 여러 손실 합
        if not torch.isfinite(loss):  # 손실 발산하며 중단
            raise RuntimeError(f"손실이 NaN/Inf입니다: {loss.item()} -- LR을 낮추거나 라벨을 확인하세요.")

        optimizer.zero_grad(set_to_none=True)   # 이전 기울기 초기화
        scaler.scale(loss).backward()           # 손실 스케일링 후 역전파
        scaler.step(optimizer)                  # 가중치 갱신
        scaler.update()                         # 스케일 값 조정

        if warmup_sched is not None:
            warmup_sched.step()   # 워밍업 학습률 갱신

        total += loss.item() * len(images)
        n_img += len(images)

    return total / max(n_img, 1)  # 평균 학습 손실


@torch.no_grad()  # 기울기 계산 X
def _validation_loss(model, loader, device):
    model.train()
    _set_bn_eval(model)   # BatchNorm만 평가 모드
    total, n = 0.0, 0
    for images, targets in loader:
        images, targets = _to_device(images, targets, device)
        total += sum(model(images, targets).values()).item() * len(images)
        n += len(images)

    return total / max(n, 1)  # 평균 검증 손실


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")  # 임시 파일 경로
    torch.save(obj, tmp)                      # 임시 파일에 먼저 저장
    os.replace(tmp, path)                     # 완료 후 교체(기존 파일 손상 방지)


## ==================== 학습 ==================== ##
# Mask R-CNN 학습, 이어하기(last.pt), 최고 성능(best.pt) 저장 #
def train_maskrcnn(
    model,                      # 학습 모델
    train_pairs,                # 학습용 이미지와 라벨 목록
    val_pairs,                  # 검증용
    device,                     # 연산 장치
    save_dir,                   # 결과 저장 폴더
    img_size: int,              # 입력 크기
    batch_size: int,            # 배치 크기
    epochs: int,                # 총 에폭 수
    lr: float,                  # 초기 학습률
    lr_step: int,               # step
    warmup_iters: int,          # 첫 에폭 워밍업 반복 수
    min_instance_pixels: int,   # 작은 치아 제외 기준
    num_workers: int,           # 데이터 로딩 프로세스 수
    seed: int,                  # 시드
    resume: bool,               # True면 이어서 학습
):
    use_amp = device.type == "cuda"   # GPU에서만 혼합 정밀도 사용
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)  # 저장 폴더 생성

    kw = dict(  # DataLoader 공통 옵션
        num_workers=num_workers,
        collate_fn=maskrcnn_collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=num_workers > 0,
    )
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(  # 학습용 : 증강 + 셔플
        ToothInstanceDataset(train_pairs, img_size, train=True, min_instance_pixels=min_instance_pixels),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        **kw,
    )
    val_dl = DataLoader(  # 검증용 : 증강/셔플 없음
        ToothInstanceDataset(val_pairs, img_size, train=False, min_instance_pixels=min_instance_pixels),
        batch_size=batch_size,
        **kw,
    )

    params = [p for p in model.parameters() if p.requires_grad]                           # 학습 대상 파라미터
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)           # 옵티마이저
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=0.1)  # 학습률 감소
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)                                # 혼합 정밀도 스케일러

    best_val, best_epoch, history = float("inf"), 0, []   # 최저 검증 손실, 해당 에폭, 기록
    start_epoch = 1
    last_path = out_dir / "last_maskrcnn.pt" # 재개용 체크포인트

    if resume and last_path.exists(): # 이어서 학습
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])          # 모델 가중치
        optimizer.load_state_dict(ckpt["optimizer"])  # 옵티마이저
        scheduler.load_state_dict(ckpt["scheduler"])  # 스케쥴러
        scaler.load_state_dict(ckpt["scaler"])        # 스케일러
        g.set_state(ckpt["gen_state"].cpu())          # 난수 상태
        best_val, best_epoch, history = ckpt["best_val"], ckpt["best_epoch"], ckpt["history"]
        start_epoch = ckpt["epoch"] + 1               # 다음 에폭부터 시작
        print(f"last_maskrcnn.pt에서 이어서 학습: epoch {ckpt['epoch']}까지 완료, best epoch {best_epoch}")

    for epoch in range(start_epoch, epochs + 1):  # 에폭 반복
        t0 = time.time()
        train_loss = _train_one_epoch(
            model, train_dl, optimizer, scaler, device, use_amp,
            warmup_iters=(warmup_iters if epoch == 1 else 0),   # 첫 에폭만 워밍업
        )
        scheduler.step()  # 학습률 스케줄 진행
        val_loss = _validation_loss(model, val_dl, device)  # 검증
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Mask R-CNN {epoch:02d}/{epochs}] train {train_loss:.4f} | val {val_loss:.4f} | {time.time() - t0:.0f}s")

        if not np.isfinite(val_loss):   # 검증 손실 이상 발생 시 중단
            raise RuntimeError("검증 손실 NaN/Inf")
        if val_loss < best_val:   # 최고 기록 갱신 시 저장
            best_val, best_epoch = val_loss, epoch
            _atomic_save(model.state_dict(), out_dir / "best_maskrcnn.pt")

        with open(out_dir / "history_maskrcnn.csv", "w", newline="") as f:  # 손실 기록 저장
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

        _atomic_save( # 매 에폭 재개용 상태 저장
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "gen_state": g.get_state(),
                "best_val": best_val,
                "best_epoch": best_epoch,
                "history": history,
            },
            last_path,
        )

    print(f"Mask R-CNN 학습 완료. best epoch {best_epoch} (val {best_val:.4f}) -> {out_dir / 'best_maskrcnn.pt'}")
    return optimizer


## ==================== 예측 ==================== ##
# 점수 임계값 이상인 치아 인스턴스를 하나의 이진 마스크로 통합 #
def union_mask(output, score_thr: float = 0.5, mask_thr: float = 0.5):
    keep = output["scores"] >= score_thr  # 점수가 기준 이상인 검출만 선택
    if keep.sum() == 0: # 없으면 전부 배경
        h, w = output["masks"].shape[-2:]
        return torch.zeros((h, w), dtype=torch.bool, device=output["masks"].device)

    return (output["masks"][keep, 0] > mask_thr).any(dim=0) # 선택한 마스크의 합집합

# 공통 evaluate_model 규격(img_rgb -> 256x256 0/1 마스크) 반환 #
def make_maskrcnn_predict_fn(model, device, img_size: int = 256, score_thr: float = 0.5):
    model.eval()  # 추론 모드

    @torch.no_grad()
    def predict_fn(img_rgb, meta=None):
        img = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)       # 입력은 RGB
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).to(device) # 텐서 변환
        output = model([tensor])[0] # 이미지 한장 예측
        pred = union_mask(output, score_thr=score_thr).cpu().numpy().astype(np.uint8)   # 0/1 마스크
        return pred

    return predict_fn # 예측 함수 자체 반환
