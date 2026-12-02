import torch


def tensors(value, path=""):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors(item, f"{path}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensors(item, f"{path}/{index}")


def equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def differences(left, right):
    """Report every tensor; metadata fingerprints intentionally differ by device."""
    a, b = dict(tensors(left)), dict(tensors(right))
    if a.keys() != b.keys():
        raise AssertionError("CPU/device state structures differ")
    result = {}
    for name, x in a.items():
        y = b[name]
        if x.shape != y.shape or x.is_floating_point() != y.is_floating_point():
            raise AssertionError(f"CPU/device shape or tensor kind differs: {name}")
        if not x.is_floating_point():
            if x.dtype != y.dtype:
                raise AssertionError(f"integer/bool dtype differs: {name}")
            result[name] = dict(unequal=int((x != y).sum()))
        else:
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError(f"nonfinite state: {name}")
            # Reporting boundary only: compare on CPU in FP64, including MPS
            # results. Never request unsupported doubles on the MPS device.
            dx, dy = x.to(device="cpu", dtype=torch.float64), y.to(device="cpu", dtype=torch.float64)
            error = float((dx - dy).abs().max()) if x.numel() else 0.0
            scale = float(dx.abs().max()) if x.numel() else 0.0
            result[name] = dict(max_absolute=error, max_scaled=error / max(1.0, scale),
                                reference_dtype=str(x.dtype), candidate_dtype=str(y.dtype))
    return result
