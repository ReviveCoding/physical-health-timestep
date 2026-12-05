"""Select the PyTorch backend and describe the device used for an experiment."""

import torch


def resolve_device(request="auto"):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(request)
    except (ValueError, RuntimeError, TypeError) as exc:
        raise ValueError("Choose auto, cpu, cuda or cuda:N.") from exc
    if device.type == "cpu" and device.index is None:
        return device
    if device.type != "cuda":
        raise ValueError("Choose auto, cpu, cuda or cuda:N.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot access a CUDA GPU. Check the driver and PyTorch CUDA build."
        )
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA index {index} is outside the visible device list.")
    return torch.device("cuda", index)


def device_info(device):
    device = resolve_device(device)
    info = {"device": str(device), "dtype": "float32", "torch": str(torch.__version__)}
    if device.type == "cuda":
        info.update(
            name=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    return info
