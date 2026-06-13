r"""
Train the Phase A depth students (Stage 9): TREATMENT (metric) vs CONTROL
(scale-free). Identical in every respect except ONE loss line.

  treatment (--mode metric):    L = masked_L1( d_pred,            d_label )
  control   (--mode scalefree): L = masked_L1( d_pred/med(d_pred), d_label/med(d_label) )

The control is architecturally denied metric information: only the relative
near/far pattern is ever graded, so it cannot learn absolute scale even in
principle. If the treatment anchors VO scale ~1.0 on val and the control
cannot, the scale provably flowed through the metric supervision channel.

Backbone: Depth-Anything-V2-Metric-Indoor-Small (HuggingFace), fine-tuned
(backbone lr 5e-6, head lr 5e-5). Fixed seed; early stop on val loss.

Usage:
  python -m src.distill.train_depth_student --mode metric    --exp exp_176
  python -m src.distill.train_depth_student --mode scalefree --exp exp_175
  python -m src.distill.train_depth_student --mode metric --overfit seq_0000  # smoke
"""

import os, json, time, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.distill.depth_dataset import OslDepthDataset

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
OUT_ROOT = r"results/distill_poc"
SEED = 1234


def masked_l1(pred, target, valid, scalefree=False):
    """The ONE-variable difference between the experiment arms lives here."""
    losses = []
    for b in range(pred.shape[0]):
        p, t, v = pred[b], target[b], valid[b]
        if v.sum() < 100:
            continue
        if scalefree:
            p = p / p[v].median().clamp(min=1e-6)
            t = t / t[v].median().clamp(min=1e-6)
        losses.append((p[v] - t[v]).abs().mean())
    if not losses:
        return None
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, loader, device, scalefree):
    model.eval()
    tot, n = 0.0, 0
    absrel, sfactors = [], []
    for batch in loader:
        img = batch["image"].to(device)
        dep = batch["depth"].to(device)
        val = batch["valid"].to(device)
        pred = model(pixel_values=img).predicted_depth
        if pred.shape[-2:] != dep.shape[-2:]:
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=dep.shape[-2:], mode="bilinear",
                align_corners=False).squeeze(1)
        loss = masked_l1(pred, dep, val, scalefree=scalefree)
        if loss is not None:
            tot += float(loss) * img.shape[0]; n += img.shape[0]
        for b in range(img.shape[0]):
            v = val[b]
            if v.sum() < 100:
                continue
            p, t = pred[b][v], dep[b][v]
            absrel.append(float(((p - t).abs() / t).mean()))
            sfactors.append(float((t.median() / p.median().clamp(min=1e-6))))
    model.train()
    return {
        "val_loss": tot / max(n, 1),
        "absrel": float(np.mean(absrel)) if absrel else None,
        "scale_factor_median": float(np.median(sfactors)) if sfactors else None,
        "scale_factor_iqr": [float(np.percentile(sfactors, q)) for q in (25, 75)]
                            if sfactors else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["metric", "scalefree"], required=True)
    ap.add_argument("--exp", required=True, help="e.g. exp_176")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--overfit", default=None,
                    help="single seq name: overfit smoke (train==val==that seq)")
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = "cuda"
    out_dir = os.path.join(OUT_ROOT, args.exp)
    os.makedirs(out_dir, exist_ok=True)
    scalefree = args.mode == "scalefree"

    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device)
    model.train()

    if args.overfit:
        train_ds = OslDepthDataset("train", augment=False,
                                   limit_seqs=[args.overfit])
        val_ds = train_ds
    else:
        train_ds = OslDepthDataset("train")
        val_ds = OslDepthDataset("val", augment=False)
    print(f"[train] mode={args.mode} exp={args.exp} "
          f"train={len(train_ds)} val={len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=2, pin_memory=True)

    backbone, head = [], []
    for name, p in model.named_parameters():
        (backbone if name.startswith("backbone") else head).append(p)
    opt = torch.optim.AdamW([{"params": backbone, "lr": 5e-6},
                             {"params": head, "lr": 5e-5}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * len(train_dl))
    scaler = torch.amp.GradScaler("cuda")

    history, best_val, bad_epochs = [], float("inf"), 0
    for epoch in range(args.epochs):
        t0, run_loss, run_n = time.time(), 0.0, 0
        for batch in train_dl:
            img = batch["image"].to(device, non_blocking=True)
            dep = batch["depth"].to(device, non_blocking=True)
            val = batch["valid"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                pred = model(pixel_values=img).predicted_depth
                if pred.shape[-2:] != dep.shape[-2:]:
                    pred = torch.nn.functional.interpolate(
                        pred.unsqueeze(1), size=dep.shape[-2:], mode="bilinear",
                        align_corners=False).squeeze(1)
                loss = masked_l1(pred, dep, val, scalefree=scalefree)
            if loss is None:
                continue
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += float(loss) * img.shape[0]; run_n += img.shape[0]

        stats = evaluate(model, val_dl, device, scalefree)
        stats.update({"epoch": epoch, "train_loss": run_loss / max(run_n, 1),
                      "secs": round(time.time() - t0, 1)})
        history.append(stats)
        print(f"[train] ep{epoch}: train {stats['train_loss']:.4f} "
              f"val {stats['val_loss']:.4f} AbsRel {stats['absrel']:.4f} "
              f"scale~{stats['scale_factor_median']:.3f} "
              f"IQR={np.round(stats['scale_factor_iqr'], 3).tolist()} "
              f"({stats['secs']}s)")
        json.dump(history, open(os.path.join(out_dir, "history.json"), "w"), indent=1)

        if stats["val_loss"] < best_val - 1e-4:
            best_val, bad_epochs = stats["val_loss"], 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        else:
            bad_epochs += 1
            if bad_epochs >= 3:
                print("[train] early stop")
                break

    json.dump({"mode": args.mode, "exp": args.exp, "model_id": MODEL_ID,
               "seed": SEED, "epochs_run": len(history),
               "best_val_loss": best_val,
               "final": history[-1] if history else None},
              open(os.path.join(out_dir, "train_summary.json"), "w"), indent=1)
    print(f"[train] done -> {out_dir}")


if __name__ == "__main__":
    main()
