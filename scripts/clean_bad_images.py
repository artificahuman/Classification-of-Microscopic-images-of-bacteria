from pathlib import Path
from PIL import Image

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def check_and_remove(root: Path):
    removed = 0
    total = 0
    for p in root.rglob("*"):
        if p.is_file() and is_image(p):
            total += 1
            try:
                with Image.open(p) as im:
                    im.verify()  # sadece doğrular, decode etmez ama çoğu bozuğu yakalar
            except Exception:
                print("SİLİNDİ (bozuk/okunamadı):", p)
                try:
                    p.unlink()
                    removed += 1
                except Exception as e:
                    print("Silinemedi:", p, "Hata:", e)
    print(f"\nBitti. Toplam kontrol: {total}, Silinen: {removed}")


def main():
    # train/val/test hepsini temizle
    for split in ["train", "val", "test"]:
        root = DATA_DIR / split
        if root.exists():
            print("\nKontrol:", root)
            check_and_remove(root)


if __name__ == "__main__":
    main()
