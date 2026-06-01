"""
hiclr_pretrain_stgcnpp.py — HiCLR-style SSL pretrain with STGCN++ backbone.

BlockGCN/STGCN 버전과 동일한 augmentation/loss/optimizer. backbone은 mmaction STGCN을
STGCN++ kwargs (gcn_adaptive='init', gcn_with_res=True, tcn_type='mstcn')로 설정.
ckpt는 STGCNPlusPlusClassifier.backbone에 바로 load 가능한 형식으로 저장 ("backbone" key).

Input:
  - data_v8 SSL windows: code/gcn/ssl/corpus/datav8_windows.npz
Output:
  - code/gcn/ssl/pretrained/hiclr_indomain_stgcnpp_<tag>_ep*.pth
  - code/gcn/ssl/pretrained/hiclr_indomain_stgcnpp_<tag>_final.pth
    (FT 시 main.py --pretrained-backbone <final.pth>)

usage:
  python ssl/scripts/hiclr_pretrain_stgcnpp.py --epochs 200 --batch-size 128 --tag v1
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
GCN_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(GCN_DIR))

from mmaction.models import STGCN

from config import H36M_GRAPH_LAYOUT


# ============================================================
# H36M 19-joint (17 + barbell 2) left-right flip mapping (for spatial flip augmentation)
# 17 ~ 18 추가: barbell_L(17) ↔ barbell_R(18) swap.
# ============================================================
H36M_LR_FLIP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13, 18, 17]


# ============================================================
# Augmentations (HiCLR tools.py 기반, H36M 17-joint 적응)
# ============================================================
def shear(seq, r=0.5):
    s1 = [random.uniform(-r, r) for _ in range(3)]
    s2 = [random.uniform(-r, r) for _ in range(3)]
    R = np.array([[1, s1[0], s2[0]],
                  [s1[1], 1, s2[1]],
                  [s1[2], s2[2], 1]], dtype=np.float32).T
    return seq @ R


def random_rotate(seq, max_deg=30):
    def rotmat(axis, ang):
        c, s = math.cos(ang), math.sin(ang)
        if axis == 0:
            return np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=np.float32).T
        if axis == 1:
            return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32).T
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float32).T

    main_axis = random.randint(0, 2)
    out = seq.copy()
    for axis in (0, 1, 2):
        ang = random.uniform(0, max_deg if axis == main_axis else 1)
        out = out @ rotmat(axis, math.radians(ang))
    return out


def random_spatial_flip(seq, p=0.5):
    if random.random() < p:
        return seq[:, H36M_LR_FLIP, :]
    return seq


def random_time_flip(seq, p=0.5):
    if random.random() < p:
        return seq[::-1].copy()
    return seq


def temporal_crop_pad(seq, ratio=6):
    T = seq.shape[0]
    pad_len = T // ratio
    if pad_len == 0:
        return seq
    front_pad = seq[:pad_len][::-1]
    back_pad = seq[-pad_len:][::-1]
    padded = np.concatenate([front_pad, seq, back_pad], axis=0)
    start = random.randint(0, pad_len * 2)
    return padded[start:start + T].copy()


def gaussian_noise(seq, sigma=0.01):
    return seq + np.random.normal(0, sigma, seq.shape).astype(np.float32)


def joint_mask(seq, p=0.1):
    T, V, C = seq.shape
    n_mask = max(1, int(V * p))
    idx = random.sample(range(V), n_mask)
    out = seq.copy()
    out[:, idx, :] = 0
    return out


def augment_strong(seq):
    seq = shear(seq, r=0.5)
    seq = random_rotate(seq, max_deg=30)
    seq = random_spatial_flip(seq, p=0.5)
    seq = temporal_crop_pad(seq, ratio=6)
    seq = gaussian_noise(seq, sigma=0.005)
    seq = joint_mask(seq, p=0.1)
    return seq


def augment_weak(seq):
    seq = shear(seq, r=0.2)
    seq = random_rotate(seq, max_deg=15)
    seq = temporal_crop_pad(seq, ratio=8)
    return seq


# ============================================================
# Dataset
# ============================================================
class SSLWindowDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.windows = data["windows"]  # (N, 100, 17, 3) float32
        print(f"[dataset] loaded {self.windows.shape} from {npz_path}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        x = self.windows[idx]  # (100, 17, 3)
        q = augment_strong(x)
        k = augment_weak(x)
        # (M=1, T, V, C) — mmaction STGCN expects (N, M, T, V, C)
        q = q[None].astype(np.float32)
        k = k[None].astype(np.float32)
        return torch.from_numpy(q), torch.from_numpy(k)


# ============================================================
# Encoder: mmaction STGCN backbone (STGCN++ config) + projection head
# ============================================================
class STGCNPPSSLEncoder(nn.Module):
    """STGCNPlusPlusClassifier와 동일한 backbone (mmaction STGCN, STGCN++ kwargs 포함).
    head만 SSL projection으로 교체. forward 출력: (N, feature_dim) for InfoNCE.

    backbone 출력 채널 = base_channels * (ch_ratio ** num_inflate_stages) = 64 * 2^2 = 256.
    STGCN++ 특화 kwargs: gcn_adaptive='init', gcn_with_res=True, tcn_type='mstcn'
      → unit_gcn에 학습형 adaptive A 잔차 + residual, TCN을 multi-scale dilated branch
        묶음(mstcn)으로 대체.
    """

    def __init__(self, feature_dim=128):
        super().__init__()
        # STGCNPlusPlusClassifier (model.py) 와 동일 config (STGCN++ kwargs 포함)
        self.backbone = STGCN(
            graph_cfg=dict(layout=H36M_GRAPH_LAYOUT, mode="spatial"),
            in_channels=3, base_channels=64,
            num_stages=10, ch_ratio=2,
            inflate_stages=[5, 8], down_stages=[5, 8],
            num_person=1, data_bn_type="VC",
            gcn_adaptive="init", gcn_with_res=True, tcn_type="mstcn",
        )
        out_ch = 64 * 2 ** 2  # 256
        self.projection = nn.Sequential(
            nn.Linear(out_ch, out_ch), nn.ReLU(inplace=True),
            nn.Linear(out_ch, feature_dim),
        )

    def forward(self, x):
        # x: (N, M=1, T, V=17, C=3)
        feat = self.backbone(x)              # (N, M, C', T', V')
        feat = feat.mean(dim=(1, 3, 4))      # (N, 256)
        return self.projection(feat)


# ============================================================
# MoCo-style HiCLR (2-branch contrastive)
# ============================================================
class HiCLRMoCo(nn.Module):
    def __init__(self, feature_dim=128, queue_size=2048, momentum=0.999, temperature=0.07):
        super().__init__()
        self.K = queue_size
        self.m = momentum
        self.T = temperature

        self.encoder_q = STGCNPPSSLEncoder(feature_dim)
        self.encoder_k = STGCNPPSSLEncoder(feature_dim)
        for p_q, p_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            p_k.data.copy_(p_q.data)
            p_k.requires_grad = False

        self.register_buffer("queue", F.normalize(torch.randn(feature_dim, queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        for p_q, p_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            p_k.data = p_k.data * self.m + p_q.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_enqueue(self, keys):
        bs = keys.shape[0]
        ptr = int(self.queue_ptr)
        end = min(ptr + bs, self.K)
        self.queue[:, ptr:end] = keys[:end - ptr].T
        self.queue_ptr[0] = end % self.K

    def forward(self, im_q, im_k):
        q = F.normalize(self.encoder_q(im_q), dim=1)
        with torch.no_grad():
            self._momentum_update()
            k = F.normalize(self.encoder_k(im_k), dim=1)

        l_pos = torch.einsum("nc,nc->n", q, k).unsqueeze(-1)
        l_neg = torch.einsum("nc,ck->nk", q, self.queue.clone().detach())
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)

        self._dequeue_enqueue(k)
        return loss, logits, labels


# ============================================================
# Training loop
# ============================================================
def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # mstcn (multi-scale dilated conv) 사용 시에도 benchmark=True 안전 (deterministic은 SSL 단계엔 불필요).
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    npz_path = Path(args.npz) if args.npz else (SCRIPT_DIR.parent / "corpus" / "datav8_windows.npz")
    dataset = SSLWindowDataset(npz_path)
    # persistent_workers: Windows(spawn)에서 num_workers>0 시 epoch마다 worker 재spawn +
    # in-memory corpus(~500MB) 재pickle을 방지 (1회만 spawn해 전 epoch 재사용).
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=(args.num_workers > 0))
    n_batches = len(loader)
    print(f"[train] {len(dataset)} windows, {n_batches} batches/epoch")

    model = HiCLRMoCo(feature_dim=args.feature_dim,
                      queue_size=args.queue_size,
                      momentum=args.momentum,
                      temperature=args.temperature).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] HiCLR-MoCo trainable params: {n_params:,}")

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    out_dir = SCRIPT_DIR.parent / "pretrained"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"hiclr_indomain_stgcnpp_log_{args.tag}.json"
    history = []

    print(f"[train] starting {args.epochs} epochs, batch_size={args.batch_size}, "
          f"lr={args.lr}, queue={args.queue_size}, momentum={args.momentum}, temp={args.temperature}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_seen = 0
        t0 = time.time()

        for im_q, im_k in loader:
            im_q = im_q.to(device, non_blocking=True)
            im_k = im_k.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                loss, logits, labels = model(im_q, im_k)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += loss.item() * im_q.size(0)
            ep_correct += (logits.argmax(dim=1) == labels).sum().item()
            ep_seen += im_q.size(0)

        scheduler.step()
        avg_loss = ep_loss / ep_seen
        top1 = ep_correct / ep_seen
        dt = time.time() - t0
        lr_cur = scheduler.get_last_lr()[0]
        log = {"epoch": epoch, "loss": avg_loss, "top1": top1,
               "lr": lr_cur, "time_s": dt}
        history.append(log)
        print(f"[ep {epoch:3d}/{args.epochs}] loss={avg_loss:.4f} top1={top1:.3f} "
              f"lr={lr_cur:.4f} dt={dt:.1f}s", flush=True)

        if epoch % 20 == 0 or epoch == args.epochs:
            ckpt = {
                "epoch": epoch,
                "backbone": model.encoder_q.backbone.state_dict(),
                "projection": model.encoder_q.projection.state_dict(),
                "args": vars(args),
            }
            ckpt_path = out_dir / f"hiclr_indomain_stgcnpp_{args.tag}_ep{epoch}.pth"
            torch.save(ckpt, ckpt_path)
            print(f"  saved: {ckpt_path}", flush=True)

        with log_path.open("w", encoding="utf-8") as fp:
            json.dump(history, fp, indent=2)

    # final = backbone only (FT 시 STGCNPlusPlusClassifier.backbone에 load)
    final_path = out_dir / f"hiclr_indomain_stgcnpp_{args.tag}_final.pth"
    torch.save({"backbone": model.encoder_q.backbone.state_dict(),
                "args": vars(args)}, final_path)
    print(f"[train] DONE. backbone weights: {final_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--feature-dim", type=int, default=128)
    p.add_argument("--queue-size", type=int, default=2048)
    p.add_argument("--momentum", type=float, default=0.999)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="v1")
    p.add_argument("--npz", type=str, default=None,
                   help="SSL window corpus npz 경로 (default: corpus/datav8_windows.npz = v7). "
                        "NLF는 corpus/nlf_windows.npz 지정")
    p.add_argument("--amp", action="store_true",
                   help="mixed precision (autocast+GradScaler). 속도↑. off(default)면 fp32 = v7 재현")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
