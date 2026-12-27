import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision
from torchvision.models import ResNet18_Weights

"""
this removes small values that contribute little to the final outcome
"""
class SimplePruner:
    def __init__(self, model, pruning_rate=0.3):
        self.model = model
        self.pruning_rate = pruning_rate

    def apply_magnitude_pruning(self):
        """Apply L1 unstructured pruning to all linear and conv layers."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                prune.l1_unstructured(
                    module,
                    name='weight',
                    amount=self.pruning_rate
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
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                try:
                    prune.remove(module, 'weight')
                except ValueError:
                    pass  # Module was not pruned

# Example usage

# print(list(module.named_parameters()))
weights = ResNet18_Weights.DEFAULT
model = torchvision.models.resnet18(weights=weights)
pruner = SimplePruner(model, pruning_rate=0.5)
pruner.apply_magnitude_pruning()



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
weights = ResNet18_Weights.DEFAULT
model = torchvision.models.resnet18(weights=weights)
pruner = ThresholdPruner(model)
threshold = pruner.apply_global_pruning(target_sparsity=0.7)
print(f"Global pruning threshold: {threshold:.6f}")


