"""
Train the U-Net on simulated disordered moire images.

    python scripts/train_unet.py --n-train 2500 --epochs 16                       # image only
    python scripts/train_unet.py --hybrid --out results/hybrid.pt              # image + GPA maps
    python scripts/train_unet.py --hybrid --residual --out results/hybrid_res.pt   # GPA + learned correction
    python scripts/train_unet.py --hetero --residual --out results/hetero_res.pt   # heterobilayers, real materials

Loss: MSE warm-up (stable means), then heteroscedastic Gaussian NLL (learns
per-pixel uncertainty). Checkpoints every epoch to results/unet.pt.
"""
import argparse, os, sys, time, json
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap.simulate import make_dataset, T_MEAN, T_STD
from moiremap.unet import MoireUNet, gaussian_nll, gpa_channels

torch.set_num_threads(2)
torch.manual_seed(0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2500)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="results/unet.pt")
    ap.add_argument("--hybrid", action="store_true", help="add GPA maps as input channels")
    ap.add_argument("--residual", action="store_true", help="hybrid: predict a correction to GPA")
    ap.add_argument("--hetero", action="store_true",
                    help="heterobilayers from real lattice constants; targets = twist + process strain")
    args = ap.parse_args()

    t0 = time.time()
    if args.hetero:
        from moiremap import hetero
        X, Y, P, infos = hetero.make_dataset(args.n_train, seed=11)
        Xv, Yv, Pv, _ = hetero.make_dataset(args.n_val, seed=12)
        X, Xv = hetero.hybrid_channels(X, P, infos), hetero.hybrid_channels(Xv, Pv, infos)
        M, S = hetero.H_MEAN, hetero.H_STD
    else:
        X, Y = make_dataset(args.n_train, seed=1)
        Xv, Yv = make_dataset(args.n_val, seed=2)
        if args.hybrid:
            X, Xv = gpa_channels(X[:, 0]), gpa_channels(Xv[:, 0])
        M, S = T_MEAN, T_STD
    norm = lambda Y: (Y - M[None, :, None, None]) / S[None, :, None, None]
    X, Y, Xv, Yv = map(torch.tensor, (X, norm(Y), Xv, norm(Yv)))
    print(f"data: {len(X)} train / {len(Xv)} val in {time.time()-t0:.0f}s", flush=True)

    model = MoireUNet(in_ch=6 if args.hetero else (5 if args.hybrid else 1), residual=args.residual)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * (len(X) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    hist = []
    for ep in range(args.epochs):
        model.train(); t = time.time()
        perm = torch.randperm(len(X))
        for i in range(0, len(X) - args.bs + 1, args.bs):
            b = perm[i:i + args.bs]
            xb, yb = X[b], Y[b]
            # augmentation: 180-degree rotation leaves twist/strain maps' values unchanged
            if torch.rand(1) < 0.5:
                xb, yb = torch.flip(xb, (2, 3)), torch.flip(yb, (2, 3))
            mu, lv = model(xb)
            loss = ((mu - yb) ** 2).mean() if ep < args.warmup else gaussian_nll(mu, lv, yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            mus = torch.cat([model(Xv[i:i+50])[0] for i in range(0, len(Xv), 50)])
        mae = ((mus - Yv).abs().mean((0, 2, 3)) * torch.tensor(S)).numpy()
        hist.append({"epoch": ep + 1, "loss": float(loss.detach()), "val_mae": mae.round(5).tolist()})
        print(f"epoch {ep+1:2d} [{time.time()-t:.0f}s] loss {loss.item():.4f}  val MAE: "
              f"twist {mae[0]:.4f} deg, exx {mae[1]:.4f}%, eyy {mae[2]:.4f}%, exy {mae[3]:.4f}%",
              flush=True)
        torch.save(model.state_dict(), args.out)
    json.dump(hist, open(args.out.replace(".pt", "_history.json"), "w"), indent=1)
    print("done", flush=True)
