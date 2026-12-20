"""Train EEGNet on imagined both fists vs both feet and test on unseen people.

Usage: python train.py [--channels all|motor|frontal] [--epochs 30] [--seed 0]
Appends one line per run to results.jsonl.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

from data import load_all
from model import EEGNet

CHANNEL_GROUPS = {
    "all": None,
    "motor": ["FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
              "CP3", "CP1", "CPz", "CP2", "CP4"],
    "frontal": ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
                "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8"],
}
T_START, T_END = 0.0, 4.0  # imagery window used for decoding (s from cue)


def accuracy(model, X, y, bs=256):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs])
            correct += (model(xb).argmax(1).numpy() == y[i:i + bs]).sum()
    return correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", choices=CHANNEL_GROUPS, default="all")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    X, y, groups, ch_names, times = load_all()
    keep_t = (times >= T_START) & (times <= T_END)
    X = X[:, :, keep_t]
    group = CHANNEL_GROUPS[args.channels]
    if group is not None:
        if not group:
            raise SystemExit(f"CHANNEL_GROUPS['{args.channels}'] is empty: fill it in first")
        X = X[:, [ch_names.index(c) for c in group], :]

    # Subject-independent split: test people are never seen in training
    gss_te = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    trva_idx, te_idx = next(gss_te.split(X, y, groups))
    gss_va = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=args.seed)
    tr_rel, va_rel = next(gss_va.split(X[trva_idx], y[trva_idx], groups[trva_idx]))
    tr_idx, va_idx = trva_idx[tr_rel], trva_idx[va_rel]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]
    Xte, yte = X[te_idx], y[te_idx]

    # Standardise each channel using training split statistics only
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-8
    Xtr = ((Xtr - mu) / sd).astype(np.float32)
    Xva = ((Xva - mu) / sd).astype(np.float32)
    Xte = ((Xte - mu) / sd).astype(np.float32)

    model = EEGNet(n_ch=X.shape[1], n_times=X.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_epoch, best_state = -1.0, -1, None
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(len(ytr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(torch.from_numpy(Xtr[b])), torch.from_numpy(ytr[b]))
            loss.backward()
            opt.step()
        val_acc = accuracy(model, Xva, yva)
        print(f"epoch {epoch:2d}  loss {loss.item():.3f}  val {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    result = {
        "model": "eegnet", "channels": args.channels, "seed": args.seed, "epochs": args.epochs,
        "best_epoch": best_epoch, "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
        "train_subjects": sorted(int(s) for s in np.unique(groups[tr_idx])),
        "val_subjects": sorted(int(s) for s in np.unique(groups[va_idx])),
        "test_subjects": sorted(int(s) for s in np.unique(groups[te_idx])),
        "val_acc": round(float(best_acc), 4),
        "test_acc": round(float(accuracy(model, Xte, yte)), 4),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    print(json.dumps(result))
    with open("results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
