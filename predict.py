import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["classes"]
    img_size = ckpt.get("img_size", 224)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, classes, img_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="models/bacteria_resnet18.pt")
    parser.add_argument("--img", required=True, help="Tahmin yapılacak görüntü yolu")
    parser.add_argument("--out", default="outputs/predicted.jpg", help="Kaydedilecek çıktı yolu")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, img_size = load_model(args.ckpt, device)

    img_path = Path(args.img)
    if not img_path.exists():
        raise FileNotFoundError(f"Görüntü bulunamadı: {img_path}")

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"OpenCV görüntüyü okuyamadı: {img_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    x = tfm(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_name = classes[pred_idx]
        conf = float(probs[pred_idx])

    text = f"{pred_name} ({conf*100:.1f}%)"
    print("Prediction:", text)

    # Üste yazı bas
    out_img = bgr.copy()
    (h, w) = out_img.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x0, y0 = 12, 12 + th + 8

    # arka plan kutusu
    cv2.rectangle(out_img, (8, 8), (8 + tw + 16, 8 + th + 20), (0, 0, 0), -1)
    cv2.putText(out_img, text, (x0, y0), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_img)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
