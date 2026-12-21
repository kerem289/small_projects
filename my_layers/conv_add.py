import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class conv_add(nn.Module):
    def __init__(self, dimensions: list[int], channels: int):
        super().__init__()
        self.kernels = nn.ParameterList()
        self.biases = nn.ParameterList()

        for i in range(0, len(dimensions), 2):
            w, h = dimensions[i], dimensions[i + 1]
            fan_in = w * h * channels
            weight = torch.randn(1, channels, h, w) * math.sqrt(2.0 / fan_in)
            self.kernels.append(nn.Parameter(weight))
            self.biases.append(nn.Parameter(torch.zeros(1)))

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        out = torch.zeros_like(x)
        for ker, bias in zip(self.kernels, self.biases):
            reps_y = math.ceil(h / ker.shape[2])
            reps_x = math.ceil(w / ker.shape[3])
            tiled = ker.repeat(1, 1, reps_y, reps_x)[:, :, :h, :w]
            out = out + x * tiled + bias
        return out + x # or x + out


def test_library():
    GREEN = "\033[92m"
    RESET = "\033[0m"
    PASSED = f"{GREEN}passed{RESET}"

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dims = [2, 2, 3, 3]
    channels = 3
    h, w = 7, 5

    model = conv_add(dims, channels).to(device)
    x_shape = torch.randn(4, channels, h, w, device=device)
    out_shape = model(x_shape)
    assert out_shape.shape == x_shape.shape
    assert torch.isfinite(out_shape).all()
    print(f"1 - Shape and finiteness test {PASSED}:", tuple(out_shape.shape))

    with torch.no_grad():
        for k in model.kernels:
            k.fill_(2.0)
        for b in model.biases:
            b.fill_(1.0)
    x_math = torch.arange(1, channels * h * w + 1, dtype=torch.float32, device=device).reshape(1, channels, h, w)
    expected = x_math * 4.0 + 2.0 # expected = x_math * 5.0 + 2.0 # 
    assert torch.allclose(model(x_math), expected)
    print(f"2 - Exact math test {PASSED}")

    teacher = conv_add(dims, channels).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    num_samples = 64
    x_data = torch.randn(num_samples, channels, h, w, device=device)
    with torch.no_grad():
        y_data = teacher(x_data)

    loader = DataLoader(TensorDataset(x_data, y_data), batch_size=16, shuffle=True)

    student = conv_add(dims, channels).to(device)
    criterion = nn.MSELoss()
    epochs = 150
    optimizer = optim.AdamW(student.parameters(), lr=5e-2, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    student.train()
    initial_loss = None
    final_loss = None

    for epoch in range(epochs):
        epoch_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            pred = student(bx)
            loss = criterion(pred, by)
            loss.backward()

            if epoch == 0 and initial_loss is None:
                for name, p in student.named_parameters():
                    assert p.grad is not None, name
                    assert torch.isfinite(p.grad).all(), name
                    assert torch.any(p.grad != 0), name

            optimizer.step()
            epoch_loss += loss.item() * bx.size(0)

        scheduler.step()
        avg_loss = epoch_loss / num_samples
        if initial_loss is None:
            initial_loss = avg_loss
        final_loss = avg_loss

    assert final_loss < 1e-4, f"Expected convergence, got {final_loss}"
    print(f"3 - Gradient and convergence test {PASSED}: {initial_loss:.4f} -> {final_loss:.6f}")

    student.eval()
    with torch.no_grad():
        x_val = torch.randn(8, channels, h, w, device=device)
        val_loss = criterion(student(x_val), teacher(x_val)).item()
    assert val_loss < 1e-4, f"Generalization failed: {val_loss}"
    print(f"4 - Generalization test {PASSED}: val_loss = {val_loss:.6f}")


if __name__ == "__main__":
    test_library()
