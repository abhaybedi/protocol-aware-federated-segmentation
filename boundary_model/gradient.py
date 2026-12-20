"""Full-batch Adam for one signed offset in millimeters."""

import csv
import json

import torch


def summarize(signed, target, total, xp):
    # Equal distances give identical probabilities. Count them separately
    # for prediction mass and overlap, without rounding or binning.
    def counts(values):
        distances, weights = xp.unique(values, return_counts=True)
        return tuple(torch.as_tensor(x.get() if hasattr(x, "get") else x, dtype=torch.float64)
                     for x in (distances, weights))

    # Move only the reduced arrays off the GPU.
    return counts(signed), counts(signed[target]), total


def soft_loss(scan, rho, epsilon):
    all_voxels, positives, total = scan

    def mass(group):
        distances, counts = group
        return torch.dot(torch.sigmoid((distances + rho) / epsilon), counts)

    return 1 - 2 * mass(positives) / (mass(all_voxels) + total)


def fit(scans, args, bounds, out, *, diameter=False):
    initial = args.cutoff if diameter else 0.
    name = "cutoff_mm" if diameter else "rho_mm"
    device = scans[0][0][0].device
    parameter = torch.nn.Parameter(torch.tensor(initial, dtype=torch.float64, device=device))
    optimizer = torch.optim.Adam([parameter], lr=args.lr)
    best = float("inf")
    with (out / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", name])
        # Score initialization and every updated parameter, including the last.
        for epoch in range(args.epochs + 1):
            optimizer.zero_grad()
            shift = -parameter if diameter else parameter
            loss = torch.stack([soft_loss(scan, shift, args.epsilon) for scan in scans]).mean()
            value, current = loss.item(), parameter.item()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            writer.writerow([epoch, value, current])
            file.flush()
            print(f"epoch={epoch} loss={value:.8f} {name}={current:+.6f}", flush=True)
            if value < best:
                best = value
                checkpoint = dict(epoch=epoch, train_loss=value, offset_mm=0. if diameter else current,
                                  epsilon_mm=args.epsilon, lr=args.lr)
                if diameter:
                    checkpoint.update(cutoff_mm=current, bounds_mm=args.bounds, initial_mm=initial,
                                      at_bound=current in bounds)
                (out / "model.json").write_text(json.dumps(checkpoint, indent=2))
            if epoch < args.epochs:
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    parameter.clamp_(*bounds)
    return checkpoint
