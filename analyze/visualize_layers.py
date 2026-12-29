import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def plot_ones_activations_3d(model, input_shape=(1, 3, 224, 224), use_abs=False, use_mean=False):
    """
    Passes an all-1s tensor through the model and plots each Conv2d layer's
    per-channel sum (or mean) in a single 3D grouped bar chart.
    
    Args:
        model: PyTorch model.
        input_shape: Tuple (B, C, H, W) matching your model's expected input.
        use_abs: If True, sums |activation| so positive/negative values don't cancel.
        use_mean: If True, averages over (H, W) so early high-res layers don't dwarf deep layers.
    """
    layers_data = []
    layer_names = []
    hooks = []

    # 1. Define a forward hook to capture each Conv2d output
    def make_hook(name):
        def hook(module, inp, out):
            # out shape: (batch, out_channels, H, W)
            act = out.detach()
            if use_abs:
                act = act.abs()
            
            # Collapse batch (0) and spatial dims (2, 3) -> 1 value per channel
            if use_mean:
                channel_vals = act.mean(dim=(0, 2, 3))
            else:
                channel_vals = act.sum(dim=(0, 2, 3))
            
            layers_data.append(channel_vals.cpu().numpy())
            layer_names.append(name)
        return hook

    # 2. Register hooks on every Conv2d layer
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(make_hook(name)))

    # 3. Run the all-1s forward pass (preserve original train/eval mode)
    was_training = model.training
    model.eval()
    try:
        ref_param = next(model.parameters())
        ones_input = torch.ones(input_shape, device=ref_param.device, dtype=ref_param.dtype)
        with torch.no_grad():
            model(ones_input)
    finally:
        # Always remove hooks and restore model mode
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    if not layers_data:
        print("No Conv2d layers were executed during the forward pass.")
        return

    # 4. Plot all layers in their own 3D lanes
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection='3d')
    colors = plt.cm.tab20(np.linspace(0, 1, len(layers_data)))

    for idx, (name, data) in enumerate(zip(layer_names, layers_data)):
        xs = np.arange(len(data))
        ax.bar(
            xs,
            data,
            zs=idx,
            zdir='y',
            color=colors[idx],
            alpha=0.8,
            width=0.8
        )

    metric = "Mean" if use_mean else "Sum"
    prefix = "Abs " if use_abs else ""
    ax.set_xlabel('Channel Index', labelpad=10)
    ax.set_ylabel('Layer', labelpad=15)
    ax.set_zlabel(f'Channel {prefix}{metric}', labelpad=10)
    ax.set_title(f'Conv2d Channel {prefix}{metric} for All-1s Input {input_shape}')

    ax.set_yticks(range(len(layer_names)))
    ax.set_yticklabels(layer_names, fontsize=8)
    ax.view_init(elev=25, azim=-60)

    plt.tight_layout()
    plt.show()
