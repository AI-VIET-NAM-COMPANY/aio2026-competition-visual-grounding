"""Đọc dữ liệu cuộc thi. Khung luôn là x1 y1 x2 y2 theo pixel của ảnh gốc."""
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


def doc_jsonl(path):
    return [json.loads(dong) for dong in Path(path).read_text("utf-8").splitlines() if dong.strip()]


def tao_transform(img_size):
    # Chỉ co ảnh về hình vuông, không cắt. Cắt ảnh sẽ làm lệch khung.
    return T.Compose([
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class GroundingDataset(Dataset):
    """train: mỗi lần lấy ngẫu nhiên một câu của vật thể.  val: lấy câu đầu tiên.  test: một câu, không có khung."""

    def __init__(self, jsonl, image_dir, img_size=224, train=False):
        self.rows = doc_jsonl(jsonl)
        self.image_dir = Path(image_dir)
        self.transform = tao_transform(img_size)
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        w, h = r["width"], r["height"]
        with Image.open(self.image_dir / r["image"]) as im:
            anh = self.transform(im.convert("RGB"))
        if "sentence" in r:
            cau = r["sentence"]
        else:
            cau = random.choice(r["sentences"]) if self.train else r["sentences"][0]
        khung = torch.zeros(4)
        if "bbox" in r:  # chuẩn hóa về [0, 1] theo kích thước ảnh gốc
            khung = torch.tensor(r["bbox"], dtype=torch.float32) / torch.tensor([w, h, w, h], dtype=torch.float32)
        return {"image": anh, "text": cau, "bbox": khung, "size": torch.tensor([w, h], dtype=torch.float32),
                "id": r.get("id", "")}


class GopLo:
    """Ghép các mẫu thành một lô và tách câu thành token."""

    def __init__(self, tokenizer, max_len):
        self.tokenizer, self.max_len = tokenizer, max_len

    def __call__(self, mau):
        tok = self.tokenizer([m["text"] for m in mau], padding="max_length", truncation=True,
                             max_length=self.max_len, return_tensors="pt")
        return {"image": torch.stack([m["image"] for m in mau]), "input_ids": tok["input_ids"],
                "attention_mask": tok["attention_mask"], "bbox": torch.stack([m["bbox"] for m in mau]),
                "size": torch.stack([m["size"] for m in mau]), "id": [m["id"] for m in mau]}
