"""
Device utilities - Unified device detection for all pipeline modules.

Supports:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon Macs)
- CPU (fallback)

Usage:
    from pipeline.device import get_device, resolve_device

    device = get_device("auto")  # Auto-detect best available
    device = get_device("mps")   # Force MPS
    device = get_device("cpu")   # Force CPU
"""

import os
import torch


def resolve_device(device: str = "auto") -> str:
    """
    Resolve device string to a valid PyTorch device.

    Args:
        device: One of "auto", "cuda", "mps", "cpu", or a specific device like "cuda:0"

    Returns:
        Valid PyTorch device string
    """
    if device == "auto":
        return _auto_detect()

    if device == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        print("⚠️  CUDA not available, falling back to CPU")
        return "cpu"

    if device == "mps":
        if _mps_available():
            return "mps"
        print("⚠️  MPS not available, falling back to CPU")
        return "cpu"

    if device == "cpu":
        return "cpu"

    # Specific device like "cuda:0", "cuda:1"
    if device.startswith("cuda"):
        if torch.cuda.is_available():
            return device
        print(f"⚠️  CUDA not available, falling back to CPU")
        return "cpu"

    # Unknown device string, return as-is
    return device


def _auto_detect() -> str:
    """Auto-detect the best available device."""
    # Prefer CUDA
    if torch.cuda.is_available():
        return "cuda"

    # Then MPS (Apple Silicon)
    if _mps_available():
        # Enable MPS fallback for unsupported ops
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"

    # Fallback to CPU
    return "cpu"


def _mps_available() -> bool:
    """Check if MPS (Metal Performance Shaders) is available."""
    try:
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except AttributeError:
        return False


def get_device(device: str = "auto") -> str:
    """
    Get a resolved device string. This is the main entry point.

    Args:
        device: Device specification. "auto" detects the best available device.

    Returns:
        PyTorch device string ("cuda", "mps", or "cpu")
    """
    return resolve_device(device)


def get_device_obj(device: str = "auto") -> torch.device:
    """
    Get a PyTorch device object.

    Args:
        device: Device specification. "auto" detects the best available device.

    Returns:
        torch.device object
    """
    return torch.device(resolve_device(device))


def print_device_info():
    """Print information about available compute devices."""
    print("🖥️  Device Information:")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA devices: {torch.cuda.device_count()}")
        print(f"   Current device: {torch.cuda.current_device()}")
        print(f"   Device name: {torch.cuda.get_device_name()}")

    print(f"   MPS available: {_mps_available()}")
    print(f"   Auto-detected: {_auto_detect()}")
