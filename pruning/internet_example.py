import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision
from torchvision.models import ResNet18_Weights
import copy

"""
this removes small values that contribute little to the final outcome
"""
class SimplePruner:
    """
    ! unstructured pruning (masks out values, does not change channel size)
    """

    def __init__(self, model, conv_pruning_rate=0.3, linear_pruning_rate=0.3):
        self.model = model
        self.conv_pruning_rate = conv_pruning_rate
        self.linear_pruning_rate = linear_pruning_rate

    def apply_magnitude_pruning(self):
        """Apply L1 unstructured pruning with separate rates for Conv2d and Linear layers."""
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                rate = self.conv_pruning_rate
            elif isinstance(module, nn.Linear):
                rate = self.linear_pruning_rate
            else:
                continue

            if rate <= 0.0:
                continue

            prune.l1_unstructured(
                module,
                name="weight",
                amount=rate,
            )
            print(f"Pruned {name}: {self.get_sparsity(module):.2%} sparse")

    def get_sparsity(self, module):
        """Calculate the sparsity of a module's weights."""
        weight = module.weight
        total = weight.nelement()
        zeros = (weight == 0).sum().item()
        return zeros / total

    def remove_pruning_reparametrization(self):
        """Make pruning permanent by removing the forward hooks."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                try:
                    prune.remove(module, "weight")
                except ValueError:
                    pass  # Module was not pruned

# Example usage

# print(list(module.named_parameters()))
"""
weights = ResNet18_Weights.DEFAULT
model = torchvision.models.resnet18(weights=weights)
pruner = SimplePruner(model, pruning_rate=0.2)
pruner.apply_magnitude_pruning()
"""

# !!! --------------------------- custom:

import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet18_Weights

class ThresholdPruner:
    def __init__(self, model):
        self.model = model
        self.masks = {}

    def compute_threshold(self, weights, percentile):
        """Compute the threshold value for a given percentile."""
        flat_weights = torch.abs(weights.flatten())
        threshold = torch.quantile(flat_weights, percentile / 100.0)
        return threshold.item()

    def create_mask(self, weights, threshold):
        """Create a binary mask based on weight magnitudes."""
        return (torch.abs(weights) >= threshold).float()

    def apply_global_pruning(self, target_sparsity):
        """Apply global magnitude pruning across all layers."""
        # Collect all weights
        all_weights = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                all_weights.append(module.weight.data.flatten())

        # Compute global threshold
        all_weights = torch.cat(all_weights)
        threshold = self.compute_threshold(all_weights, target_sparsity * 100)

        # Apply masks
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                mask = self.create_mask(module.weight.data, threshold)
                self.masks[name] = mask
                module.weight.data *= mask

        return threshold

    def apply_masks_during_training(self):
        """Re-apply masks after gradient updates to maintain sparsity."""
        for name, module in self.model.named_modules():
            if name in self.masks:
                module.weight.data *= self.masks[name]

# Example: Prune 70% of weights globally
"""
weights = ResNet18_Weights.DEFAULT
model = torchvision.models.resnet18(weights=weights)
pruner = ThresholdPruner(model)
threshold = pruner.apply_global_pruning(target_sparsity=0.7)
print(f"Global pruning threshold: {threshold:.6f}")
"""

def unstructured_prune_model(model, conv_pruning_rate = 0.3, linear_pruning_rate = 0.1, accuracy_sacrifice = 0.0, testing = None, device=None, batch_size=128):


    if accuracy_sacrifice == 0.0:
        pruner = SimplePruner(model, linear_pruning_rate)
        pruner.apply_magnitude_pruning()
        return model, copy.deepcopy(model), [], []
    else:
        pruner = SimplePruner(model, 0.0, linear_pruning_rate)
        initial_accuracy = testing(model, device, batch_size)
        pruning_increase = 0.01

        max_accuracy = initial_accuracy
        max_model = copy.deepcopy(model)
        current_accuracy = initial_accuracy

        rates = [0.0]
        accuracies = [initial_accuracy]

        while (initial_accuracy - current_accuracy < accuracy_sacrifice) and (pruner.conv_pruning_rate + pruning_increase < 1.0):
            pruner.remove_pruning_reparametrization()

            pruner.conv_pruning_rate = round(pruner.conv_pruning_rate + pruning_increase, 4)
            pruner.apply_magnitude_pruning()
            current_accuracy = testing(model, device, batch_size)
            if current_accuracy > max_accuracy:
                max_accuracy = current_accuracy
                max_model = copy.deepcopy(model)
            
            rates.append(pruner.conv_pruning_rate)
            accuracies.append(current_accuracy)


    return model, max_model, rates, accuracies