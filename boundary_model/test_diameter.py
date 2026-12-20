import numpy as np
import torch
from nibabel.affines import apply_affine

from diameter import aligned_points, diameters, retain
from gradient import soft_loss, summarize


def test_diameter():
    labels = np.zeros((15, 11, 9), dtype=int)
    labels[2, 5, :] = 1
    labels[7:12, 3:8, :] = 9
    affine = np.diag([-.5, .5, 1., 1.])
    affine[:3, 3] = [20., -10., 4.]
    points = apply_affine(affine, [[2, 5, 4], [9, 5, 4], [100, 0, 0]])
    inside, ids = aligned_points(points, labels, affine)
    assert ids.tolist() == [1, 9]
    values, missing = diameters(labels, affine, inside, ids)
    assert not missing
    target = labels[labels > 0] == 9
    np.testing.assert_allclose(values, np.where(target, 2.5, .5))
    np.testing.assert_array_equal(retain(values, 1.), target)
    assert retain(values, .5).all()

    cutoff = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    total = int(target.sum()) + 3  # Target voxels outside the merge still count.
    loss = soft_loss(summarize(values, target, total, np), -cutoff, .2)
    p = torch.sigmoid((torch.from_numpy(values) - cutoff) / .2)
    torch.testing.assert_close(loss, 1 - 2 * p[target].sum() / (p.sum() + total))
    loss.backward()
    assert cutoff.grad.item() != 0
    print(f"cutoff gradient={cutoff.grad.item():.6f}")


if __name__ == "__main__":
    test_diameter()
