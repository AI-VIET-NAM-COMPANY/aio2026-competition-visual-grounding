"""TransVG: ghép token [REG], token ảnh và token câu vào một transformer, rồi dự đoán khung từ [REG]."""
import timm
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

BACKBONE = {  # tên ngắn -> tên trong timm
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "vit_b": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "convnext_b": "convnext_base.fb_in22k_ft_in1k",
    "convnextv2_b": "convnextv2_base.fcmae_ft_in22k_in1k",
}
TEXT = "distilbert-base-uncased"  # đổi sang "bert-base-uncased" để thử bộ mã hóa câu lớn hơn


class TransVG(nn.Module):
    def __init__(self, backbone="swin_t", img_size=224, max_len=20, dim=256, layers=4, pretrained=True):
        super().__init__()
        self.cau_hinh = {"backbone": backbone, "img_size": img_size, "max_len": max_len, "dim": dim, "layers": layers}
        self.vision = timm.create_model(BACKBONE[backbone], pretrained=pretrained, num_classes=0)
        self.text = AutoModel.from_pretrained(TEXT) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(TEXT))
        with torch.no_grad():
            n_anh = self._token_anh(torch.zeros(1, 3, img_size, img_size)).shape[1]
        self.vision_proj = nn.Linear(self.vision.num_features, dim)
        self.text_proj = nn.Linear(self.text.config.hidden_size, dim)
        self.reg = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, 1 + n_anh + max_len, dim) * 0.02)
        lop = nn.TransformerEncoderLayer(dim, 8, dim * 4, 0.1, batch_first=True)
        self.fusion = nn.TransformerEncoder(lop, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 4))

    def _token_anh(self, x):
        v = self.vision.forward_features(x)
        if v.ndim == 3:                                    # ViT: bỏ token CLS
            return v[:, self.vision.num_prefix_tokens:]
        if v.shape[-1] == self.vision.num_features:        # Swin: [B, H, W, C]
            return v.flatten(1, 2)
        return v.flatten(2).transpose(1, 2)                # ConvNeXt: [B, C, H, W]

    def forward(self, image, input_ids, attention_mask):
        v = self.vision_proj(self._token_anh(image))
        t = self.text_proj(self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        x = torch.cat([self.reg.expand(len(v), -1, -1), v, t], 1) + self.pos
        bo_qua = torch.cat([torch.zeros(x.shape[0], 1 + v.shape[1], dtype=torch.bool, device=x.device),
                            attention_mask == 0], 1)
        cx, cy, w, h = self.head(self.fusion(x, src_key_padding_mask=bo_qua)[:, 0]).float().sigmoid().unbind(-1)
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1)  # xyxy trong [0, 1]


def iou_giou(a, b, eps=1e-7):
    """a, b: [N, 4] dạng xyxy. Trả IoU và GIoU của từng cặp."""
    giao = (torch.min(a[:, 2:], b[:, 2:]) - torch.max(a[:, :2], b[:, :2])).clamp(min=0).prod(1)
    hop = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - giao
    bao = (torch.max(a[:, 2:], b[:, 2:]) - torch.min(a[:, :2], b[:, :2])).prod(1)
    iou = giao / (hop + eps)
    return iou, iou - (bao - hop) / (bao + eps)
