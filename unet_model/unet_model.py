import json
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

def get_unet_transform(img_size: int):
  # 이미지 전처리
  return transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),  # (H, W, RGB) → (RGB, H, W), 픽셀을 0~1로 변환
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

def _rasterize_gt_mask(lbl_path, size: int) -> np.ndarray:
    """JSON 폴리곤 좌표를 2D 이진 마스크(0/1)로 변환 (모듈 독립 실행용)"""
    meta = json.loads(Path(lbl_path).read_text(encoding="utf-8-sig"))
    mask = np.zeros((size, size), dtype=np.uint8)
    for t in meta.get("tooth", []):
        pts = np.round(np.array(t["segmentation"])).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask

class TeethSegmentationDataset(Dataset):
    """치아 이미지-마스크 쌍 PyTorch Dataset"""

    def __init__(self, data_pairs, img_size: int):
        self.data_pairs = data_pairs
        self.img_size = img_size
        self.transform = get_unet_transform(img_size)

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, index):
        image_path, label_path = self.data_pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image_tensor = self.transform(image)

        mask = _rasterize_gt_mask(label_path, size=self.img_size)
        return image_tensor, torch.from_numpy(mask).long()

def build_unet(encoder_name: str = "resnet34", encoder_weights: str = "imagenet", in_channels: int = 3, classes: int = 2):
    """ U-Net 모델 생성"""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=2,
    )
    return model

def train_unet(
    model,
    train_pairs,
    val_pairs,
    device,
    save_path,
    img_size: int,
    batch_size: int,
    epochs: int,
    lr: float,
    num_workers: int,
    seed: int,
):
    """U-Net 학습 및 검증 루프 (최고 성능 가중치 자동 저장)"""
    train_loader = DataLoader(
        TeethSegmentationDataset(train_pairs, img_size=img_size),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TeethSegmentationDataset(val_pairs, img_size=img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # 옵티마이저, loss 함수 설정
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        # 1. 학습
        model.train()
        total_loss, correct_pixels, total_pixels = 0.0, 0, 0

        for images, masks in tqdm(train_loader, desc=f"[U-Net] Epoch {epoch + 1}/{epochs}"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, masks)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                predicted = torch.argmax(logits, dim=1)
                correct_pixels += (predicted == masks).sum().item()
                total_pixels += masks.numel()
                total_loss += loss.item() * masks.numel()

        # 2. 검증
        model.eval()
        val_total_loss, val_correct_pixels, val_total_pixels = 0.0, 0, 0

        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = loss_fn(logits, masks)

                predicted = torch.argmax(logits, dim=1)
                val_correct_pixels += (predicted == masks).sum().item()
                val_total_pixels += masks.numel()
                val_total_loss += loss.item() * masks.numel()

        train_loss = total_loss / total_pixels
        train_acc = correct_pixels / total_pixels
        val_loss = val_total_loss / val_total_pixels
        val_acc = val_correct_pixels / val_total_pixels

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f" -> 최고 성능 갱신! 모델 저장 완료 (Val Loss: {val_loss:.4f})")

    return optimizer


def make_unet_predict_fn(model, device, img_size: int):
    """공통 evaluate_model 규격(img_rgb, meta -> 256x256 0/1 마스크)에 맞춘 예측 함수 반환"""
    transform = get_unet_transform(img_size)
    model.eval()

    @torch.no_grad()
    def predict_fn(img_rgb, meta=None):
        pil_img = Image.fromarray(img_rgb)
        x = transform(pil_img).unsqueeze(0).to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        return pred

    return predict_fn
