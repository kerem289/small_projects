import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision
import copy
import matplotlib.pyplot as plt
import numpy as np
import math


class StructuredPruner:
    def __init__(self, model):
        self.model = model

    def compute_filter_importance_abs(self, conv_layer):
        """Compute importance scores for each filter using L1 norm."""
        weights = conv_layer.weight.data
        importance = torch.sum(torch.abs(weights), dim=(1, 2, 3))
        return importance

    def compute_filter_importance_sort_abs(self, conv_layer):
        """Compute sorted importance scores for each filter using L1 norm."""
        weights = conv_layer.weight.data
        importance = torch.sum(torch.abs(weights), dim=(1, 2, 3))
        return importance.sort()[0]

    def compute_filter_importance(self, conv_layer):
        """Compute importance scores for each filter using L1 norm."""
        weights = conv_layer.weight.data
        importance = torch.sum(weights, dim=(1, 2, 3))
        return importance

    def compute_filter_importance_sort(self, conv_layer):
        """Compute sorted importance scores for each filter using L1 norm."""
        weights = conv_layer.weight.data
        importance = torch.sum(weights, dim=(1, 2, 3))
        return importance.sort()[0]

    def prune_conv_layer(self, conv_layer, bn_layer, prune_ratio):
        """Prune filters from a convolutional layer."""
        importance = self.compute_filter_importance_abs(conv_layer)
        num_filters = conv_layer.out_channels
        num_to_prune = int(num_filters * prune_ratio)
        num_to_keep = num_filters - num_to_prune

        # Get indices of filters to keep (highest importance)
        _, keep_indices = torch.topk(importance, num_to_keep)
        keep_indices = keep_indices.sort()[0]
        device = conv_layer.weight.device
        dtype = conv_layer.weight.dtype

        # Create new smaller conv layer
        new_conv = nn.Conv2d(
            in_channels=conv_layer.in_channels,
            out_channels=num_to_keep,
            kernel_size=conv_layer.kernel_size,
            stride=conv_layer.stride,
            padding=conv_layer.padding,
            dilation=conv_layer.dilation,
            groups=conv_layer.groups,
            bias=conv_layer.bias is not None,
            padding_mode=conv_layer.padding_mode
        ).to(device=device, dtype=dtype)

        # Copy selected filters
        with torch.no_grad():
            new_conv.weight.copy_(conv_layer.weight[keep_indices])
            if conv_layer.bias is not None:
                new_conv.bias.copy_(conv_layer.bias[keep_indices])

        # Create new batch norm if present
        new_bn = None
        if bn_layer is not None:
            new_bn = nn.BatchNorm2d(
                num_to_keep,
                eps=bn_layer.eps,
                momentum=bn_layer.momentum,
                affine=bn_layer.affine,
                track_running_stats=bn_layer.track_running_stats
            ).to(device=device, dtype=dtype)
            with torch.no_grad():
                if bn_layer.affine:
                    new_bn.weight.copy_(bn_layer.weight[keep_indices])
                    new_bn.bias.copy_(bn_layer.bias[keep_indices])
                if bn_layer.track_running_stats:
                    new_bn.running_mean.copy_(bn_layer.running_mean[keep_indices])
                    new_bn.running_var.copy_(bn_layer.running_var[keep_indices])
                    new_bn.num_batches_tracked.copy_(bn_layer.num_batches_tracked)

        return new_conv, new_bn, keep_indices

    def adjust_next_layer(self, next_conv, keep_indices):
        """Adjust the input channels of the next layer."""
        device = next_conv.weight.device
        dtype = next_conv.weight.dtype
        new_conv = nn.Conv2d(
            in_channels=len(keep_indices),
            out_channels=next_conv.out_channels,
            kernel_size=next_conv.kernel_size,
            stride=next_conv.stride,
            padding=next_conv.padding,
            dilation=next_conv.dilation,
            groups=next_conv.groups,
            bias=next_conv.bias is not None,
            padding_mode=next_conv.padding_mode
        ).to(device=device, dtype=dtype)

        with torch.no_grad():
            new_conv.weight.copy_(next_conv.weight[:, keep_indices])
            if next_conv.bias is not None:
                new_conv.bias.copy_(next_conv.bias)

        return new_conv


def plot_layers_3d(model, pruner, sort_filters=False): # plot layers in 3d
    layers_data = []
    layer_names = []

    # 1. Collect all Conv2d layers first (don't plot inside the loop)
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            imp = pruner.compute_filter_importance(module).detach().cpu().numpy()
            if sort_filters:
                imp = np.sort(imp)[::-1]  # Optional: makes the pruning drop-off obvious
            layers_data.append(imp)
            layer_names.append(name)

    if not layers_data:
        print("No Conv2d layers found.")
        return

    # 2. Plot all layers in a single 3D figure
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Give every layer its own distinct color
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

    ax.set_xlabel('Filter Index', labelpad=10)
    ax.set_ylabel('Layer', labelpad=15)
    ax.set_zlabel('L1 Importance', labelpad=10)
    ax.set_title('Conv2d Filter Importance by Layer (3D View)')

    # Label each depth lane with its exact layer name
    ax.set_yticks(range(len(layer_names)))
    ax.set_yticklabels(layer_names, fontsize=8)

    # Set a clean starting camera angle (you can rotate it interactively)
    ax.view_init(elev=25, azim=-60)
    plt.tight_layout()
    plt.show()

def plot_layers_grid(model, pruner, cols=3, use_abs=True, sort_by_weight=True):
    layers = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if use_abs:
                w_imp = pruner.compute_filter_importance_abs(m).detach().cpu().numpy()
            else:
                w_imp = pruner.compute_filter_importance(m).detach().cpu().numpy()

            bias = m.bias.detach().cpu().numpy() if m.bias is not None else None

            # Sort BOTH weights and bias using the SAME filter order
            if sort_by_weight:
                order = np.argsort(w_imp)
                w_imp = w_imp[order]
                if bias is not None:
                    bias = bias[order]

            layers.append((name, w_imp, bias))

    rows = math.ceil(len(layers) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.5 * rows))
    axes = np.array(axes).flatten()

    for ax, (name, w_imp, bias) in zip(axes, layers):
        x = np.arange(len(w_imp))

        # Left Y-axis: Weight importance (bars)
        b1 = ax.bar(x, w_imp, color='skyblue', edgecolor='navy', width=0.8, label='Weight Imp.')
        ax.set_title(f"{name} ({len(w_imp)} filters)", fontsize=10)
        ax.set_xlabel('Filter Index (sorted)' if sort_by_weight else 'Filter Index', fontsize=8)
        ax.set_ylabel('Weight Importance', color='navy', fontsize=8)
        ax.tick_params(axis='y', labelcolor='navy')
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        # Right Y-axis: Bias (line + markers), if the layer has a bias
        if bias is not None:
            ax2 = ax.twinx()
            l1 = ax2.plot(x, bias, color='crimson', marker='o', markersize=2.5,
                          linewidth=1.0, alpha=0.85, label='Bias')
            ax2.axhline(0, color='crimson', linestyle=':', linewidth=0.8, alpha=0.5)
            ax2.set_ylabel('Bias', color='crimson', fontsize=8)
            ax2.tick_params(axis='y', labelcolor='crimson')

            # Combine legends from both axes
            handles = [b1] + l1
            labels = [h.get_label() for h in handles]
            ax.legend(handles, labels, fontsize=7, loc='upper left')
        else:
            ax.legend(fontsize=7, loc='upper left')
            ax.text(0.98, 0.95, 'No bias', transform=ax.transAxes,
                    ha='right', va='top', fontsize=7, color='gray')

    # Hide unused subplot slots
    for ax in axes[len(layers):]:
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def sequential_show(model, pruner):
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            data = pruner.compute_filter_importance(module)
            data = data.cpu().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # 1. Bar chart of frequency values by index
            axes[0].bar(range(len(data)), data, color='skyblue', edgecolor='navy')
            axes[0].set_title('Frequency List Values (by Index)')
            axes[0].set_xlabel('Index')
            axes[0].set_ylabel('Frequency Value')
            axes[0].grid(axis='y', linestyle='--', alpha=0.7)

            # 2. Histogram of the frequency distribution
            axes[1].hist(data, bins=15, color='salmon', edgecolor='darkred', alpha=0.8)
            axes[1].set_title('Distribution of Frequency Values')
            axes[1].set_xlabel('Value Range')
            axes[1].set_ylabel('Count')
            axes[1].grid(axis='y', linestyle='--', alpha=0.7)

            plt.tight_layout()
            plt.show()

def structured_prune_model(model, conv_pruning_rate = 0.3, accuracy_sacrifice = 0.0, testing = None, device=None, batch_size=128):
    pruner = StructuredPruner(model)

    #print(pruner.compute_filter_importance(model.conv1.fused_conv))
    plot_layers_grid(model, pruner, use_abs=False, sort_by_weight=False, cols=3)

    return
    