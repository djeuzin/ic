import torch
import torch.nn.functional as F


def odin(data, model, device=None, temperature=1000.0, perturbation=1e-4):
    if device is None:
        device = next(model.parameters()).device
    model.to(device).eval()

    scores = []
    for xb, _ in data:
        xb = xb.to(device).requires_grad_(True)

        logits = model(xb) / temperature
        labels = logits.argmax(dim=1)
        loss = F.cross_entropy(logits, labels)

        # Gradient w.r.t. the input only (no param grads accumulated)
        (grad,) = torch.autograd.grad(loss, xb)

        # x~ = x - eps * sign(grad of CE)  -> pushes the max softmax up
        x_pert = xb.detach() - perturbation * torch.sign(grad)

        with torch.no_grad():
            probs = F.softmax(model(x_pert) / temperature, dim=1)
        scores.append(probs.max(dim=1).values.cpu())

    return torch.cat(scores).numpy()