"""開放詞彙偵測器（OWL-ViT／OWLv2，Hugging Face transformers）：輸入文字提示，不需訓練。

延續期中專題 Owl_Sam（NanoOWL＝OWL-ViT B/32）。PC 上直接用 transformers 執行。
- 影像先補成正方形（用畫面邊緣顏色），避免縮放變形；OWLv2 的框本來就以補成正方形後的邊長為基準。
- tiles>1 時把畫面切成 tiles×tiles 塊（含重疊）分別偵測，再合併＋NMS，對小物件有幫助。
- prompts 為「類別 → 同義提示清單」，同一類別取各提示分數最大值。
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import batched_nms

MODELS = {
    "owlvit-b32": "google/owlvit-base-patch32",
    "owlvit-b16": "google/owlvit-base-patch16",
    "owlv2-b16": "google/owlv2-base-patch16-ensemble",
}


def tile_rois(w, h, tiles, overlap=0.15):
    if tiles <= 1:
        return [(0, 0, w, h)]
    tw, th = w / tiles, h / tiles
    ox, oy = tw * overlap, th * overlap
    return [(int(max(0, c * tw - ox)), int(max(0, r * th - oy)), int(min(w, (c + 1) * tw + ox)), int(min(h, (r + 1) * th + oy)))
            for r in range(tiles) for c in range(tiles)]


def pad_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    fill = np.median(np.concatenate([img[0], img[-1]]), axis=0).astype(np.uint8)
    out = np.empty((s, s, 3), np.uint8)
    out[:] = fill
    out[:h, :w] = img
    return out, s


class OwlDetector:
    def __init__(self, model="owlv2-b16", device="cuda", fp16=True):
        from transformers import AutoProcessor, Owlv2ForObjectDetection, OwlViTForObjectDetection
        name = MODELS.get(model, model)
        cls = Owlv2ForObjectDetection if "owlv2" in name else OwlViTForObjectDetection
        self.dtype = torch.float16 if fp16 else torch.float32
        try:
            model = cls.from_pretrained(name, torch_dtype=self.dtype)
        except ValueError:
            # 只有 pytorch_model.bin（沒有 safetensors）時，新版 transformers 要求 torch≥2.6 才肯讀；
            # 這裡自己用 weights_only=True 讀進來（不執行檔案中的程式碼）。
            from huggingface_hub import hf_hub_download
            from transformers import AutoConfig
            model = cls(AutoConfig.from_pretrained(name))
            sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            assert not [k for k in missing if "position_ids" not in k], missing
            model = model.to(self.dtype)
        self.model = model.to(device).eval()
        self.proc = AutoProcessor.from_pretrained(name)
        self.device = device
        self.set_prompts({"object": ["an object"]})

    def set_prompts(self, prompts: dict[str, list[str]]):
        """prompts：{類別名稱: [提示1, 提示2, ...]}。文字只編碼一次。"""
        self.classes = list(prompts)
        texts, group = [], []
        for ci, (c, ps) in enumerate(prompts.items()):
            for p in ps:
                texts.append(p)
                group.append(ci)
        tok = self.proc.tokenizer(texts, padding="max_length", max_length=16, return_tensors="pt")
        self._ids = tok["input_ids"].to(self.device)
        self._mask = tok["attention_mask"].to(self.device)
        self._group = torch.tensor(group, device=self.device)

    @torch.no_grad()
    def __call__(self, frame_bgr, tiles=1, threshold=0.01, nms_iou=0.5, max_det=300):
        """回傳 (N,6)：x1,y1,x2,y2,score,class_id（像素座標）。"""
        rgb = frame_bgr[..., ::-1]
        H, W = rgb.shape[:2]
        rois = tile_rois(W, H, tiles)
        crops, sides = zip(*(pad_square(np.ascontiguousarray(rgb[y1:y2, x1:x2])) for x1, y1, x2, y2 in rois))
        pix = self.proc.image_processor(images=list(crops), return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        B, Q = len(crops), len(self._ids)
        out = self.model(input_ids=self._ids.repeat(B, 1), attention_mask=self._mask.repeat(B, 1), pixel_values=pix)
        logits = out.logits.float().sigmoid()                     # (B, P, Q)
        nC = len(self.classes)
        cls_score = torch.full((*logits.shape[:2], nC), 0.0, device=self.device)
        for c in range(nC):
            cls_score[..., c] = logits[..., self._group == c].max(-1).values
        score, label = cls_score.max(-1)                           # (B, P)
        boxes = out.pred_boxes.float()                             # cx,cy,w,h，相對補成正方形後的邊長
        all_b, all_s, all_l = [], [], []
        for i, ((x1, y1, _, _), s) in enumerate(zip(rois, sides)):
            keep = score[i] >= threshold
            b = boxes[i][keep] * s
            xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
            xyxy[:, 0::2] += x1
            xyxy[:, 1::2] += y1
            all_b.append(xyxy), all_s.append(score[i][keep]), all_l.append(label[i][keep])
        b, s, l = torch.cat(all_b), torch.cat(all_s), torch.cat(all_l)
        b[:, 0::2] = b[:, 0::2].clamp(0, W)
        b[:, 1::2] = b[:, 1::2].clamp(0, H)
        ok = ((b[:, 2] - b[:, 0]) > 2) & ((b[:, 3] - b[:, 1]) > 2)
        b, s, l = b[ok], s[ok], l[ok]
        k = batched_nms(b, s, torch.zeros_like(l), nms_iou)[:max_det]   # 不分類別 NMS：同一個工件只留一個框
        return torch.cat([b[k], s[k, None], l[k, None].float()], 1).cpu().numpy()
