"""
Model efficiency measurement utilities.
Computes parameter count, FLOPs, and FPS for a given PyTorch model.

Usage:
    from util.efficiency import measure_efficiency

    measure_efficiency(model, input_shape=(1, 3, 256, 256), device='cuda')
"""


import time
import torch


def _cleanup_thop_hooks(model: torch.nn.Module):
    """
    Thoroughly remove thop's forward hooks and custom attributes from all modules.
    thop.profile() registers forward hooks on every leaf module — those hooks are
    NOT automatically unregistered and will fire on any subsequent forward pass,
    causing AttributeError on modules that lack total_ops.

    We clear _forward_hooks and _backward_hooks on every submodule, then strip the
    custom attributes thop injected. This should leave the model clean for later
    evaluate() / FPS measurement.
    """
    for m in model.modules():

        m._forward_hooks.clear()
        m._backward_hooks.clear()

        for attr in ("total_ops", "total_params"):
            if hasattr(m, attr):
                try:
                    delattr(m, attr)
                except Exception:
                    pass


def count_params(model: torch.nn.Module):
    """Return (total_params_M, trainable_params_M)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


def count_flops(model: torch.nn.Module, input_shape=(1, 3, 256, 256), device='cuda'):
    """
    Compute FLOPs using thop (recommended: pip install thop).
    Returns FLOPs in G, or None on failure.
    """
    try:
        from thop import profile

        dummy = torch.randn(*input_shape).to(device)
        model.eval()
        flops, _ = profile(model, inputs=(dummy,), verbose=False)

        _cleanup_thop_hooks(model)

        return flops / 1e9
    except ImportError:
        print("  [WARN] thop not installed. Install with: pip install thop")
        return None
    except Exception as e:
        print(f"  [WARN] FLOPs calculation failed: {e}")
        _cleanup_thop_hooks(model)
        return None


def measure_fps(
    model: torch.nn.Module,
    input_shape=(1, 3, 256, 256),
    device='cuda',
    num_iters=200,
    warmup=20,
):
    """
    Measure pure model inference FPS (GPU synchronized).

    Args:
        model: the PyTorch model
        input_shape: dummy input shape, e.g. (1, 3, 256, 256)
        device: 'cuda' or 'cpu'
        num_iters: number of timed forward passes
        warmup: warmup iterations (not timed)
    Returns:
        FPS (samples per second)
    """
    model.eval()
    dummy = torch.randn(*input_shape).to(device)

    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_iters):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    fps = (num_iters * input_shape[0]) / elapsed
    return fps


def measure_efficiency(model: torch.nn.Module, input_shape=(1, 3, 256, 256), device='cuda', num_iters=200):
    """
    Print parameter count, FLOPs, and FPS for a model.
    Call this once in eval-only mode before running the evaluation loop.
    """
    print("\n" + "=" * 60)
    print("  Model Efficiency Metrics")
    print("=" * 60)

    total_m, trainable_m = count_params(model)
    print(f"  Params:      {total_m:.2f} M total ({trainable_m:.2f} M trainable)")

    fps = measure_fps(model, input_shape, device, num_iters)
    print(f"  FPS:         {fps:.2f}  (batch={input_shape[0]}, iters={num_iters})")

    flops = count_flops(model, input_shape, device)
    if flops is not None:
        print(f"  FLOPs:       {flops:.2f} G")

    print("=" * 60 + "\n")

    return {
        "params_total_M": total_m,
        "params_trainable_M": trainable_m,
        "flops_G": flops,
        "fps": fps,
    }
