"""Huấn luyện mô hình mẫu. Bị ngắt thì chạy lại đúng lệnh cũ, chương trình học tiếp từ last.pt.

    python train.py --data data --out runs/swin_t
"""
import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import GopLo, GroundingDataset
from models import BACKBONE, TEXT, TransVG, iou_giou


@torch.no_grad()
def danh_gia(model, loader, device):
    model.eval()
    ds = []
    for b in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = model(b["image"].to(device), b["input_ids"].to(device), b["attention_mask"].to(device))
        s = b["size"].to(device).repeat(1, 2)
        ds.append(iou_giou(p * s, b["bbox"].to(device) * s)[0])
    iou = torch.cat(ds)
    return (iou >= 0.5).float().mean().item(), iou.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", choices=BACKBONE, default="swin_t")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=59)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = TransVG(a.backbone).to(device)
    gop = GopLo(AutoTokenizer.from_pretrained(TEXT), model.cau_hinh["max_len"])
    chung = dict(batch_size=a.batch_size, num_workers=a.workers, collate_fn=gop, pin_memory=True)
    tr = DataLoader(GroundingDataset(data / "train.jsonl", data / "images", train=True), shuffle=True, drop_last=True, **chung)
    va = DataLoader(GroundingDataset(data / "val.jsonl", data / "images"), **chung)

    cu = [p for n, p in model.named_parameters() if n.startswith(("vision.", "text."))]
    moi = [p for n, p in model.named_parameters() if not n.startswith(("vision.", "text."))]
    opt = torch.optim.AdamW([{"params": cu, "lr": 3e-5}, {"params": moi, "lr": 1e-4}], weight_decay=0.01)
    tong, khoi_dong = a.epochs * len(tr), 500
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / khoi_dong, 0.5 * (1 + math.cos(math.pi * min(s / tong, 1)))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    bat_dau, tot, da_danh_gia = 0, -1.0, True
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
        scaler.load_state_dict(c["scaler"])
        bat_dau, tot, da_danh_gia = c["epoch"], c["tot"], c["da_danh_gia"]
        print(f"Học tiếp sau epoch {bat_dau}")

    def luu_last(epoch, xong):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "tot": tot, "da_danh_gia": xong}, out / "last.pt")

    def cuoi_epoch(epoch):
        nonlocal tot
        acc, iou = danh_gia(model, va, device)
        print(f"Epoch {epoch}: val Acc@0.5 {acc:.4f} | val IoU {iou:.4f}", flush=True)
        if acc > tot:
            tot = acc
            torch.save({"cau_hinh": model.cau_hinh, "model": model.state_dict()}, out / "model.pt")
        luu_last(epoch, True)

    if not da_danh_gia:  # lần trước bị ngắt giữa lúc đánh giá
        cuoi_epoch(bat_dau)

    for e in range(bat_dau, a.epochs):
        model.train()
        t0, tong_loss = time.time(), 0.0
        for b in tqdm(tr, desc=f"Epoch {e + 1}/{a.epochs}", mininterval=20):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p = model(b["image"].to(device), b["input_ids"].to(device), b["attention_mask"].to(device))
            g = b["bbox"].to(device)
            loss = 5 * (p - g).abs().mean() + 2 * (1 - iou_giou(p, g)[1]).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tong_loss += loss.item()
        print(f"Epoch {e + 1}: loss {tong_loss / len(tr):.4f} | {time.time() - t0:.0f} giây", flush=True)
        luu_last(e + 1, False)  # lưu trước khi đánh giá để lỗi ở bước sau không làm mất epoch này
        cuoi_epoch(e + 1)
    print(f"Xong. val Acc@0.5 tốt nhất {tot:.4f}, trọng số ở {out / 'model.pt'}")


if __name__ == "__main__":
    main()
