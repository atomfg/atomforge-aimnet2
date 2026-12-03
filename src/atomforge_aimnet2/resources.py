"""Translate atomforge's resource names into torch's.

aimnet runs in float32 only, so only the device needs a translation. Plain
strings, so this can be tested on the host without torch.
"""

from atomforge_core.resources.resource_models import ResolvedResources

_DEVICES = {"cpu": "cpu", "cuda": "cuda"}


def torch_device(resolved: ResolvedResources) -> str:
    """Name of the torch device, for aimnet's calculator."""
    if resolved.accelerator is None:
        return "cpu"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for aimnet2: {resolved.accelerator!r}"
        ) from None
