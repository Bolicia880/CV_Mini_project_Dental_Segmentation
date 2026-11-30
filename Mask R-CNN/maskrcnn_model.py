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


def _polygon_to_points(seg, w: int, h: int, s: int):
    """[원본 3번 셀 polygon_to_points] JSON 폴리곤 좌표를 s x s 크기 cv2.fillPoly용 배열로 변환"""
    if not seg:
        return None
    try:
        arr = np.asarray(seg, dtype=np.float32)
    except (ValueError, TypeError):
        return None
    if not np.isfinite(arr).all() or arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        return None
    arr[:, 0] *= s / w
    arr[:, 1] *= s / h
    arr = np.clip(np.round(arr), 0, s - 1).astype(np.int32)
    return arr.reshape(-1, 1, 2)


class ToothInstanceDataset(Dataset):
    """[원본 4번 셀 ToothDataset] 치아 개별 인스턴스(masks, boxes, labels) 반환 데이터셋"""

    def __init__(self, items, img_size: int = 256, train: bool = False, min_instance_pixels: int = 20):
        self.items = items
        self.img_size = img_size
        self.train = train
        self.min_instance_pixels = min_instance_pixels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_p, mask_p = self.items[idx]
        img = cv2.imread(str(img_p))
        if img is None:
            raise ValueError(f"이미지를 읽을 수 없습니다: {img_p}")
        h, w = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        s = self.img_size
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)

        with open(mask_p, "r", encoding="utf-8-sig") as f:
            meta = json.load(f)

        instances = []
        for tooth_info in meta.get("tooth", []):
            pts = _polygon_to_points(tooth_info.get("segmentation"), w, h, s)
            if pts is None:
                continue
            inst_m = np.zeros((s, s), dtype=np.uint8)
            cv2.fillPoly(inst_m, [pts], 1)
            if inst_m.sum() > self.min_instance_pixels:
                instances.append(inst_m)

        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
                instances = [inst[:, ::-1] for inst in instances]
            img = np.clip(
                img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20),
                0,
                255,
            )
            img = np.ascontiguousarray(img)
            instances = [np.ascontiguousarray(inst) for inst in instances]

        image = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)

        if len(instances) > 0:
            masks = torch.from_numpy(np.stack(instances)).to(dtype=torch.uint8)
            boxes = masks_to_boxes(masks).float()
            boxes[:, 2:] += 1
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, s)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, s)
        else:
            masks = torch.zeros((0, s, s), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": torch.ones((len(masks),), dtype=torch.int64),
            "masks": masks,
            "image_id": torch.tensor(idx),
        }
        return image, target


def maskrcnn_collate_fn(batch):
    """[원본 4번 셀 collate] 이미지별 객체 수가 다른 배치를 튜플로 묶음"""
    return tuple(zip(*batch))


def build_maskrcnn(
    img_size: int = 256,
    num_classes: int = 2,
    scratch: bool = False,
    anchor_sizes=None,
    box_nms_thr: float = 0.5,
):
    """[원본 5번 셀 build_model] ResNet50-FPN 기반 Mask R-CNN 생성"""
    kwargs = dict(
        min_size=img_size,
        max_size=img_size,
        box_detections_per_img=50,
        box_nms_thresh=box_nms_thr,
    )
    if scratch:
        model = maskrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, trainable_backbone_layers=5, **kwargs
        )
    else:
        model = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT, trainable_backbone_layers=3, **kwargs
        )

    if anchor_sizes is not None:
        assert len(anchor_sizes) == 5, "FPN 출력이 5개 층이므로 anchor_sizes도 5개여야 합니다."
        sizes = tuple((int(a),) for a in anchor_sizes)
        model.rpn.anchor_generator = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))

    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
    in_ch = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_ch, 256, num_classes)
    return model


def _to_device(images, targets, device):
    images = [i.to(device) for i in images]
    targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]
    return images, targets


def _set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def _train_one_epoch(model, loader, optimizer, scaler, device, use_amp, warmup_iters=0):
    model.train()
    warmup_sched = None
    if warmup_iters > 0:
        n = min(warmup_iters, len(loader) - 1)
        if n > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, total_iters=n)
    total, n_img = 0.0, 0
    for images, targets in loader:
        images, targets = _to_device(images, targets, device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = sum(model(images, targets).values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"손실이 NaN/Inf입니다: {loss.item()} -- LR을 낮추거나 라벨을 확인하세요.")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if warmup_sched is not None:
            warmup_sched.step()
        total += loss.item() * len(images)
        n_img += len(images)
    return total / max(n_img, 1)


@torch.no_grad()
def _validation_loss(model, loader, device):
    model.train()
    _set_bn_eval(model)
    total, n = 0.0, 0
    for images, targets in loader:
        images, targets = _to_device(images, targets, device)
        total += sum(model(images, targets).values()).item() * len(images)
        n += len(images)
    return total / max(n, 1)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_maskrcnn(
    model,
    train_pairs,
    val_pairs,
    device,
    save_dir,
    img_size: int = 256,
    batch_size: int = 4,
    epochs: int = 30,
    lr: float = 5e-3,
    lr_step: int = 8,
    warmup_iters: int = 500,
    min_instance_pixels: int = 20,
    num_workers: int = 2,
    seed: int = 42,
    resume: bool = True,
):
    """[원본 8번 셀 train] Mask R-CNN 학습, 이어하기(last.pt), 최고 성능(best.pt) 저장"""
    use_amp = device.type == "cuda"
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kw = dict(
        num_workers=num_workers,
        collate_fn=maskrcnn_collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=num_workers > 0,
    )
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(
        ToothInstanceDataset(train_pairs, img_size, train=True, min_instance_pixels=min_instance_pixels),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        **kw,
    )
    val_dl = DataLoader(
        ToothInstanceDataset(val_pairs, img_size, train=False, min_instance_pixels=min_instance_pixels),
        batch_size=batch_size,
        **kw,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val, best_epoch, history = float("inf"), 0, []
    start_epoch = 1
    last_path = out_dir / "last_maskrcnn.pt"

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        g.set_state(ckpt["gen_state"].cpu())
        best_val, best_epoch, history = ckpt["best_val"], ckpt["best_epoch"], ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        print(f"last_maskrcnn.pt에서 이어서 학습: epoch {ckpt['epoch']}까지 완료, best epoch {best_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        train_loss = _train_one_epoch(
            model, train_dl, optimizer, scaler, device, use_amp,
            warmup_iters=(warmup_iters if epoch == 1 else 0),
        )
        scheduler.step()
        val_loss = _validation_loss(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Mask R-CNN {epoch:02d}/{epochs}] train {train_loss:.4f} | val {val_loss:.4f} | {time.time() - t0:.0f}s")

        if not np.isfinite(val_loss):
            raise RuntimeError("검증 손실 NaN/Inf")
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            _atomic_save(model.state_dict(), out_dir / "best_maskrcnn.pt")

        with open(out_dir / "history_maskrcnn.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

        _atomic_save(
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


def union_mask(output, score_thr: float = 0.5, mask_thr: float = 0.5):
    """[원본 7번 셀 union_mask] 점수 임계값 이상인 치아 인스턴스를 하나의 이진 마스크로 통합"""
    keep = output["scores"] >= score_thr
    if keep.sum() == 0:
        h, w = output["masks"].shape[-2:]
        return torch.zeros((h, w), dtype=torch.bool, device=output["masks"].device)
    return (output["masks"][keep, 0] > mask_thr).any(dim=0)


def make_maskrcnn_predict_fn(model, device, img_size: int = 256, score_thr: float = 0.5):
    """[원본 10번 셀 make_mrcnn_predictor] 공통 evaluate_model 규격(img_rgb -> 256x256 0/1 마스크) 반환"""
    model.eval()

    @torch.no_grad()
    def predict_fn(img_rgb, meta=None):
        img = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        output = model([tensor])[0]
        pred = union_mask(output, score_thr=score_thr).cpu().numpy().astype(np.uint8)
        return pred

    return predict_fn
