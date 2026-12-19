"""Chạy mô hình trên bộ test và ghi predictions.txt đúng định dạng nộp.

    python predict.py --data_dir data/test --weights runs/swin_t/model.pt --output predictions.txt

Mỗi dòng là mã câu rồi x1 y1 x2 y2 theo pixel của ảnh gốc, ví dụ  q48213 103.0 299.0 237.0 476.0
Đội được sửa tự do, miễn là file ghi ra đúng định dạng nộp bài.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import GopLo, GroundingDataset
from models import TEXT, TransVG


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = TransVG(**c["cau_hinh"], pretrained=False)
    model.load_state_dict(c["model"])
    model.to(device).eval()
    test = Path(a.data_dir)
    ds = GroundingDataset(test / "cau_hoi.jsonl", test / "images", c["cau_hinh"]["img_size"])
    loader = DataLoader(ds, a.batch_size, num_workers=a.workers,
                        collate_fn=GopLo(AutoTokenizer.from_pretrained(TEXT), c["cau_hinh"]["max_len"]))
    dong = []
    for b in tqdm(loader):
        p = model(b["image"].to(device), b["input_ids"].to(device), b["attention_mask"].to(device)).cpu()
        p = p * b["size"].repeat(1, 2)               # từ [0, 1] về pixel ảnh gốc
        p[:, 2:] = torch.max(p[:, 2:], p[:, :2] + 1)  # khung rộng và cao ít nhất 1 pixel
        dong += [f"{i} " + " ".join(f"{v:.1f}" for v in k) for i, k in zip(b["id"], p.tolist())]
    Path(a.output).write_text("\n".join(dong) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(dong)} dòng vào {a.output}")


if __name__ == "__main__":
    main()
