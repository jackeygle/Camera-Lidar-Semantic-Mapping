"""Segmentation models for the teacher study, behind one interface:

  model.loss(images, labels) -> scalar     images: float (B,3,H,W) normalised with model.mean/std; labels: long (B,H,W),
                                            values 0..8 = unified classes 1..9, 255 = ignore
  model.logits(images) -> (B, 9, H, W)     class scores at the input resolution

Kinds:
  segformer   HF SegFormer-B5 (ADE20K-pretrained), new 9-class head; segformer_b0/b1/b2: the smaller students
  mask2former HF Mask2Former Swin-L (ADE20K semantic), new 9-class query classifier; its own mask + class losses
  dinov2      HF DINOv2 ViT-L backbone + a light decoder on 4 intermediate layers (patch 14: inputs are resized to a
              multiple of 14 inside the model)
  hrnet       RELLIS HRNet+OCR (benchmark code), initialised from the RELLIS weights, 9-class heads, OCR aux loss 0.4
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 9
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping"


class SegFormer(nn.Module):
    mean, std = IMAGENET_MEAN, IMAGENET_STD

    def __init__(self, hf_id="nvidia/segformer-b5-finetuned-ade-640-640"):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation

        self.net = SegformerForSemanticSegmentation.from_pretrained(hf_id, num_labels=NUM_CLASSES,
                                                                    ignore_mismatched_sizes=True)

    def logits(self, x):
        return F.interpolate(self.net(pixel_values=x).logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def loss(self, x, y):
        return F.cross_entropy(self.logits(x), y, ignore_index=255)

    def param_groups(self, lr):
        backbone = [p for n, p in self.named_parameters() if "decode_head" not in n]
        head = [p for n, p in self.named_parameters() if "decode_head" in n]
        return [{"params": backbone, "lr": lr}, {"params": head, "lr": 10 * lr}]


class Mask2Former(nn.Module):
    mean, std = IMAGENET_MEAN, IMAGENET_STD

    def __init__(self, hf_id="facebook/mask2former-swin-large-ade-semantic"):
        super().__init__()
        from transformers import Mask2FormerForUniversalSegmentation

        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(
            hf_id, num_labels=NUM_CLASSES, id2label={i: str(i) for i in range(NUM_CLASSES)},
            label2id={str(i): i for i in range(NUM_CLASSES)}, ignore_mismatched_sizes=True)

    def loss(self, x, y):
        mask_labels, class_labels = [], []
        for lab in y:
            classes = [c for c in torch.unique(lab).tolist() if c != 255]
            if not classes:  # all-ignore crop: one dummy mask that covers nothing
                classes = [0]
            mask_labels.append(torch.stack([(lab == c).float() for c in classes]))
            class_labels.append(torch.tensor(classes, device=x.device))
        return self.net(pixel_values=x, mask_labels=mask_labels, class_labels=class_labels).loss

    def logits(self, x):
        out = self.net(pixel_values=x)
        cls = out.class_queries_logits.softmax(-1)[..., :-1]  # drop the "no object" class
        masks = F.interpolate(out.masks_queries_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.einsum("bqc,bqhw->bchw", cls, masks.sigmoid())

    def param_groups(self, lr):
        backbone = [p for n, p in self.named_parameters() if "pixel_level_module.encoder" in n]
        rest = [p for n, p in self.named_parameters() if "pixel_level_module.encoder" not in n]
        return [{"params": backbone, "lr": 0.1 * lr}, {"params": rest, "lr": lr}]


class DinoV2(nn.Module):
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    layers = (6, 12, 18, 24)

    def __init__(self, hf_id="facebook/dinov2-large"):
        super().__init__()
        from transformers import Dinov2Model

        self.backbone = Dinov2Model.from_pretrained(hf_id)
        d = self.backbone.config.hidden_size
        self.fuse = nn.Sequential(nn.Conv2d(4 * d, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
                                  nn.Conv2d(512, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256),
                                  nn.ReLU(inplace=True))
        self.refine = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128),
                                    nn.ReLU(inplace=True), nn.Conv2d(128, NUM_CLASSES, 1))

    def logits(self, x):
        h, w = x.shape[-2:]
        hp, wp = max(14, round(h / 14) * 14), max(14, round(w / 14) * 14)
        xi = F.interpolate(x, size=(hp, wp), mode="bilinear", align_corners=False)
        hs = self.backbone(pixel_values=xi, output_hidden_states=True).hidden_states
        gh, gw = hp // 14, wp // 14
        feats = [hs[i][:, 1:, :].transpose(1, 2).reshape(x.shape[0], -1, gh, gw) for i in self.layers]  # drop CLS
        f = self.fuse(torch.cat(feats, 1))
        f = F.interpolate(f, scale_factor=4, mode="bilinear", align_corners=False)
        return F.interpolate(self.refine(f), size=(h, w), mode="bilinear", align_corners=False)

    def loss(self, x, y):
        return F.cross_entropy(self.logits(x), y, ignore_index=255)

    def param_groups(self, lr):
        return [{"params": self.backbone.parameters(), "lr": 0.1 * lr},
                {"params": list(self.fuse.parameters()) + list(self.refine.parameters()), "lr": lr}]


class HRNet(nn.Module):
    mean, std = (0.54218053, 0.64250553, 0.56620195), (0.54218052, 0.64250552, 0.56620194)
    hrnet_dir = os.path.join(ROOT, "third_party/RELLIS-3D/benchmarks/HRNet-Semantic-Segmentation-HRNet-OCR")
    cfg = "experiments/rellis/seg_hrnet_ocr_w48_train_512x1024_sgd_lr1e-2_wd5e-4_bs_12_epoch484.yaml"

    def __init__(self, weights=os.path.join(ROOT, "data/models/hrnet_ocr_rellis/best.pth")):
        super().__init__()
        if not hasattr(np, "int"):  # the 2020 HRNet code uses np.int, removed in numpy 2
            np.int = int
        sys.path.insert(0, os.path.join(self.hrnet_dir, "lib"))
        from config import config
        from models import seg_hrnet_ocr

        config.defrost()
        config.merge_from_file(os.path.join(self.hrnet_dir, self.cfg))
        config.MODEL.PRETRAINED = ""
        config.DATASET.NUM_CLASSES = NUM_CLASSES
        config.freeze()
        self.net = seg_hrnet_ocr.get_seg_model(config)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        own = self.net.state_dict()
        state = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}  # class heads re-initialised
        self.net.load_state_dict(state, strict=False)  # its SyncBatchNorm acts as BatchNorm without torch.distributed

    def _outs(self, x):
        return [F.interpolate(o, size=x.shape[-2:], mode="bilinear", align_corners=True) for o in self.net(x)]

    def logits(self, x):
        return self._outs(x)[-1]

    def loss(self, x, y):
        aux, main = self._outs(x)
        return 0.4 * F.cross_entropy(aux, y, ignore_index=255) + F.cross_entropy(main, y, ignore_index=255)

    def param_groups(self, lr):
        return [{"params": self.parameters(), "lr": lr}]


class Ensemble(nn.Module):
    """Frozen teachers whose class distributions are averaged (distillation targets and evaluation).
    members: list of (kind, checkpoint path). Mask2Former scores are normalised per pixel to a distribution."""
    mean, std = IMAGENET_MEAN, IMAGENET_STD

    def __init__(self, members):
        super().__init__()
        self.kinds = [k for k, _ in members]
        nets = []
        for kind, ckpt in members:
            m = build(kind)
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            m.load_state_dict(state.get("model", state))
            nets.append(m.eval().requires_grad_(False))
        self.nets = nn.ModuleList(nets)

    @torch.no_grad()
    def probs(self, x, temperature=1.0):
        out = 0
        for kind, net in zip(self.kinds, self.nets):
            z = net.logits(x).float()
            if kind == "mask2former":
                p = z.clamp_min(1e-6) ** (1.0 / temperature)
                p = p / p.sum(1, keepdim=True)
            else:
                p = torch.softmax(z / temperature, dim=1)
            out = out + p / len(self.nets)
        return out

    def logits(self, x):
        return torch.log(self.probs(x).clamp_min(1e-8))


SEGFORMER_IDS = {"segformer": "nvidia/segformer-b5-finetuned-ade-640-640",
                 "segformer_b0": "nvidia/segformer-b0-finetuned-ade-512-512",
                 "segformer_b1": "nvidia/segformer-b1-finetuned-ade-512-512",
                 "segformer_b2": "nvidia/segformer-b2-finetuned-ade-512-512"}


def build(kind):
    if kind in SEGFORMER_IDS:
        return SegFormer(SEGFORMER_IDS[kind])
    return {"mask2former": Mask2Former, "dinov2": DinoV2, "hrnet": HRNet}[kind]()
