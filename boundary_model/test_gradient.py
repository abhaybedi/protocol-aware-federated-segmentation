import numpy as np
import torch

from gradient import soft_loss, summarize
from train import prediction


def test_offset():
    signed = np.array([-1., -.5, .5, -.5, -1.])
    target = np.array([False, True, True, True, False])
    total = 4  # One extra target voxel outside the crop.
    rho = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    loss = soft_loss(summarize(signed, target, total, np), rho, .2)
    p = torch.sigmoid((torch.from_numpy(signed) + rho) / .2)
    torch.testing.assert_close(loss, 1 - 2 * p[target].sum() / (p.sum() + total))
    loss.backward()
    assert rho.grad.item() < 0
    assert prediction(signed, 0).sum() == 1
    assert np.array_equal(prediction(signed, .5), target)
    print(f"gradient={rho.grad.item():.6f}, hard mask expanded from 1 to 3 voxels")


if __name__ == "__main__":
    test_offset()
