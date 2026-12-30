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

def compute_mean_masks(w_imp, threshold_factor=0.5):
    """
    Computes boolean masks for keeping and pruning channels based on dual thresholds.

    Args:
        w_imp (np.ndarray): 1D array of filter importance scores.
        threshold_factor (float): Factor to scale the mean (default: 0.5).

    Returns:
        keep_mask (np.ndarray): True for filters to retain.
        prune_mask (np.ndarray): True for filters to drop (near zero).
        pos_avg (float): Positive threshold.
        neg_avg (float): Negative threshold.
    """

    pos_vals = w_imp[w_imp >= 0]
    neg_vals = w_imp[w_imp <= 0]

    pos_avg = np.mean(pos_vals) * threshold_factor if pos_vals.size > 0 else 0.0 # positive average
    neg_avg = np.mean(neg_vals) * threshold_factor if neg_vals.size > 0 else 0.0 # negative average

    # Prune channels falling in the near-zero dead band
    prune_mask = (w_imp > neg_avg) & (w_imp < pos_avg)
    keep_mask = ~prune_mask

    return keep_mask, prune_mask, pos_avg, neg_avg

def compute_percentage_masks(w_imp_abs, prune_percentage=30.0):
    """
    Computes keep and prune masks by thresholding absolute importance values.

    Args:
        w_imp_abs (np.ndarray): 1D array of absolute filter importance scores
                                (already passed through compute_filter_importance_abs).
        prune_percentage (float): Percentage of channels to prune (0.0 to 100.0).
    """

    threshold = np.percentile(w_imp_abs, prune_percentage)

    prune_mask = w_imp_abs < threshold
    keep_mask = ~prune_mask

    return keep_mask, prune_mask

def plot_layers_grid(model, pruner, cols=3, use_abs=False, sort_by_weight=True):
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
                """
                ? sort by bias:
                order = np.argsort(bias)
                bias = bias[order]
                w_imp = w_imp[order]
                """
                order = np.argsort(w_imp)
                w_imp = w_imp[order]
                if bias is not None:
                    bias = bias[order]
                
            layers.append((name, w_imp, bias))

    rows = math.ceil(len(layers) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.5 * rows))
    axes = np.array(axes).flatten()    

    for ax, (name, w_imp, bias) in zip(axes, layers):
        positive_weights = np.where(w_imp >= 0, w_imp, -1)
        negatives_weights = np.where(w_imp < 0, w_imp, 1)

        positive_average = 0.0
        negative_average = 0.0

        if positive_weights.size > 0:
            pos_w = positive_weights[positive_weights >= 0]
            positive_average = np.mean(pos_w) * 0.5
        if negatives_weights.size >= 0:
            neg_w = negatives_weights[negatives_weights < 0]
            negative_average = np.mean(neg_w) * 0.5

        x = np.arange(len(w_imp))

        # Left Y-axis: Weight importance (bars)
        b1 = ax.bar(x, w_imp, color='skyblue', edgecolor='navy', width=0.8, label='Weight Imp.')

        pos_mean_ax = ax.axhline(positive_average, color='navy', linestyle='--', linewidth=1.0, alpha=0.7, label='Mean Imp.')
        neg_mean_ax = ax.axhline(negative_average, color='navy', linestyle='--', linewidth=1.0, alpha=0.7, label='Mean Imp.')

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
            # handles = [b1] + l1
            handles = [b1, pos_mean_ax, neg_mean_ax] + l1
            labels = [h.get_label() for h in handles]
            ax.legend(handles, labels, fontsize=7, loc='upper left')
        else:
            """
            handles = [b1, l_mean]
            labels = [h.get_label() for h in handles]
            ax.legend(handles, labels, fontsize=7, loc='upper left')
            """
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

def model_display(model, use_abs=False, sort_by_weight=False, cols=3):
    """
    use this after fusing conv layer + batch norm together for maximum inference
    """
    pruner = StructuredPruner(model)

    #print(pruner.compute_filter_importance(model.conv1.fused_conv))
    plot_layers_grid(model, pruner, use_abs=use_abs, sort_by_weight=sort_by_weight, cols=cols)

    return

def prune_mean(model, use_abs = False): # ! accuracy drops a lot

    """
    prune a range using mean of conv layers
    """
    pruner = StructuredPruner(model)
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            # 1. Compute importance WITHOUT sorting
            if use_abs:
                w_imp = pruner.compute_filter_importance_abs(m).detach().cpu().numpy()
            else:
                w_imp = pruner.compute_filter_importance(m).detach().cpu().numpy()

            # 2. Get keep/prune masks
            keep_mask, prune_mask, pos_avg, neg_avg = compute_mean_masks(w_imp, threshold_factor=0.0)

            # 3. Get integer indices
            keep_indices = np.where(keep_mask)[0]
            prune_indices = np.where(prune_mask)[0]

            print(f"Layer {name}: {len(prune_indices)} / {len(w_imp)} channels marked for pruning")

            # Example A: Soft Pruning (Zero out pruned filters)
            with torch.no_grad():
                m.weight.data[prune_indices] = 0.0
                if m.bias is not None:
                    m.bias.data[prune_indices] = 0.0

    return model

def prune_percentage(model, prune_percentage=30.0): # ??? doesn't work as well as expected
    """
    Zeroes out the weights and biases of the weakest channels based on a target percentage.
    """
    # Prevent PyTorch from tracking these changes as gradient operations
    pruner = StructuredPruner(model)
    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                # 1. Compute raw, unsorted importance
                w_imp = pruner.compute_filter_importance_abs(m).detach().cpu().numpy()

                # 2. Get the mask for this specific layer
                keep_mask, prune_mask = compute_percentage_masks(w_imp, prune_percentage)
                prune_indices = np.where(prune_mask)[0]

                # 3. Soft-prune weights (out_channels dim is dim 0)
                m.weight.data[prune_indices] = 0.0

                # 4. Soft-prune bias if it exists
                if m.bias is not None:
                    m.bias.data[prune_indices] = 0.0

                actual_pruned_pct = (len(prune_indices) / len(w_imp)) * 100
                print(f"Layer {name:20} | Pruned {len(prune_indices):4}/{len(w_imp):4} channels ({actual_pruned_pct:.1f}%)")


def register_channel_mask_hooks(conv_layer, keep_mask_np):
    """
    Locks pruned channels to 0 during fine_tune() by zeroing their gradients
    automatically during loss.backward().
    Hook is the thing that runs each layer forward pass
    """
    device = conv_layer.weight.device

    # Weight mask shape: (out_channels, 1, 1, 1)
    w_mask = torch.tensor(keep_mask_np, dtype=torch.float32, device=device).view(-1, 1, 1, 1)

    with torch.no_grad():
        conv_layer.weight.data *= w_mask # zero out weigths

    # Register backward hook on weight to prevent optimizer from reviving pruned filters
    w_hook = conv_layer.weight.register_hook(lambda grad: grad * w_mask) # so loss.backward does not update zeroed out weight
    hooks = [w_hook]

    # Do the same for bias (which is always present after merging BN into Conv)
    if conv_layer.bias is not None:
        b_mask = torch.tensor(keep_mask_np, dtype=torch.float32, device=device)
        with torch.no_grad():
            conv_layer.bias.data *= b_mask
        b_hook = conv_layer.bias.register_hook(lambda grad: grad * b_mask) # so loss.backward does not update zeroed out bias
        hooks.append(b_hook)

    return hooks

def compute_active_prune_mask(w_imp_abs, current_keep_mask, prune_pct):
    """
    Computes which additional channels to prune out of the currently ACTIVE channels.
    """
    active_indices = np.where(current_keep_mask)[0]
    if len(active_indices) == 0:
        return current_keep_mask

    active_imp = w_imp_abs[active_indices]
    threshold = np.percentile(active_imp, prune_pct)

    # Mark active filters below threshold as False (pruned)
    newly_pruned = active_indices[active_imp < threshold]
    new_keep_mask = current_keep_mask.copy()
    new_keep_mask[newly_pruned] = False

    return new_keep_mask

def iterative_backward_prune_and_finetune(
    model,
    pruner,
    fine_tune_fn,
    prune_pct_per_step=4.0,
    num_rounds=2,
    skip_first_and_last=True
):
    """
    !! THIS WORKS
    Prunes Conv2d layers from last to first, calling fine_tune_fn after each layer.

    Args:
        model (nn.Module): BN-fused PyTorch model.
        pruner: Your pruner object with `compute_filter_importance_abs(m)`.
        fine_tune_fn (callable): Function `fine_tune_fn(model)` that trains/fine-tunes the model.
        prune_pct_per_step (float): Percentage of active channels to prune per step.
        num_rounds (int): Number of backward passes over the network.
        skip_first_and_last (bool): Whether to protect the first and final Conv2d layers.
    """
    # 1. Gather all Conv2d layers
    conv_layers = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]

    if skip_first_and_last and len(conv_layers) > 2:
        target_layers = conv_layers[1:-1]
    else:
        target_layers = conv_layers

    target_layers = list(reversed(target_layers))

    # Track cumulative keep_masks and active hooks per layer so hooks don't stack up
    keep_masks = {
        name: np.ones(m.weight.shape[0], dtype=bool) for name, m in target_layers
    }
    active_hooks = {name: [] for name, _ in target_layers}

    for round_idx in range(1, num_rounds + 1):
        print(f"\n================ PRUNING ROUND {round_idx}/{num_rounds} ================")

        for name, m in target_layers:
            w_imp_abs = pruner.compute_filter_importance_abs(m).detach().cpu().numpy()

            # 2. Update cumulative keep mask for this layer
            updated_keep_mask = compute_active_prune_mask(
                w_imp_abs, keep_masks[name], prune_pct_per_step
            )
            keep_masks[name] = updated_keep_mask

            # 3. Remove old hooks from previous rounds (if any) and register updated mask hooks
            for h in active_hooks[name]:
                h.remove()
            active_hooks[name] = register_channel_mask_hooks(m, updated_keep_mask)

            # Log pruning status
            total_ch = len(updated_keep_mask)
            kept_ch = np.sum(updated_keep_mask)
            pruned_ch = total_ch - kept_ch
            print(f"[Pruned] {name:20} | Kept: {kept_ch:4}/{total_ch:4} ({pruned_ch/total_ch*100:.1f}% zeroed)")

            # 4. Fine-tune the model to recover accuracy before moving to the next layer
            print(f"   --> Fine-tuning model after pruning {name}...")
            fine_tune_fn(model)

    return model, keep_masks, active_hooks
