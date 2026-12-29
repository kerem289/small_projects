import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def plot_ones_activations_grid(
    model,
    input_shape=(1, 3, 224, 224),
    cols=3,
    use_abs=False,
    use_mean=False,
    sort_channels=False,
    prune_ratio=None,
):
    """
    Passes an all-1s tensor through the model and plots each Conv2d layer's
    per-channel sum (or mean) in a 2D grid of subplots (includes Conv2d bias).
    """
    layers = []
    hooks = []

    # 1. Capture each Conv2d output via forward hook (already includes bias)
    def make_hook(name):
        def hook(module, inp, out):
            act = out.detach()
            if use_abs:
                act = act.abs()

            # Sum or mean across batch (0) and spatial dims (2, 3) -> 1 value per channel
            channel_vals = act.mean(dim=(0, 2, 3)) if use_mean else act.sum(dim=(0, 2, 3))
            data = channel_vals.cpu().numpy()

            if sort_channels:
                data = np.sort(data)[::-1]  # Descending order

            layers.append((name, data))
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(make_hook(name)))

    # 2. Run all-1s forward pass safely in eval mode
    was_training = model.training
    model.eval()
    try:
        ref_param = next(model.parameters())
        ones_input = -torch.ones(input_shape, device=ref_param.device, dtype=ref_param.dtype)
        with torch.no_grad():
            model(ones_input)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    if not layers:
        print("No Conv2d layers were executed during the forward pass.")
        return

    # 3. Plot 2D grid
    rows = math.ceil(len(layers) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
    axes = np.atleast_1d(axes).flatten()

    metric = "Mean" if use_mean else "Sum"
    prefix = "Abs " if use_abs else ""
    ylabel = f"Channel {prefix}{metric}"

    for ax, (name, data) in zip(axes, layers):
        # Color negative bars differently when not using abs()
        bar_colors = ['skyblue' if v >= 0 else 'salmon' for v in data]
        ax.bar(range(len(data)), data, color=bar_colors, edgecolor='navy', width=0.8)
        ax.axhline(0, color='black', linewidth=0.8)

        if prune_ratio is not None:
            threshold = np.quantile(np.abs(data) if not use_abs else data, prune_ratio)
            ax.axhline(
                threshold,
                color='crimson',
                linestyle='--',
                linewidth=1.2,
                label=f'Cutoff ({threshold:.2f})'
            )
            ax.legend(fontsize=7)

        ax.set_title(f"{name} ({len(data)} channels)", fontsize=10)
        ax.set_xlabel('Channel Index', fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Hide any unused empty subplot slots
    for ax in axes[len(layers):]:
        ax.axis('off')

    plt.tight_layout()
    plt.show()
