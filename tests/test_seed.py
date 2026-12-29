
import random
import numpy as np
import torch

from model.seed import set_seed


def test_seed_reproducibility():
    set_seed(42)

    python_first = random.random()
    numpy_first = np.random.rand()
    torch_first = torch.rand(1)

    set_seed(42)

    python_second = random.random()
    numpy_second = np.random.rand()
    torch_second = torch.rand(1)

    assert python_first == python_second
    assert numpy_first == numpy_second
    assert torch.equal(torch_first, torch_second)
