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


def fit(scans, args, bounds, out):
    rho = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.Adam([rho], lr=args.lr)
    best = float("inf")
    with (out / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "rho_mm"])
        # Score initialization and every updated parameter, including the last.
        for epoch in range(args.epochs + 1):
            optimizer.zero_grad()
            loss = torch.stack([soft_loss(scan, rho, args.epsilon) for scan in scans]).mean()
            value, offset = loss.item(), rho.item()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            writer.writerow([epoch, value, offset])
            file.flush()
            print(f"epoch={epoch} loss={value:.8f} rho={offset:+.6f} mm", flush=True)
            if value < best:
                best = value
                checkpoint = dict(epoch=epoch, train_loss=value, offset_mm=offset,
                                  epsilon_mm=args.epsilon, lr=args.lr)
                (out / "model.json").write_text(json.dumps(checkpoint, indent=2))
            if epoch < args.epochs:
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    rho.clamp_(*bounds)
    return checkpoint
