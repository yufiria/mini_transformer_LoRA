from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainLog:
    step: int
    train_loss: float
    val_loss: float


def evaluate(model, val_loader: DataLoader, device: torch.device, max_batches: int = 20) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
            if i + 1 >= max_batches:
                break
    model.train()
    return sum(losses) / max(len(losses), 1)


def train_model(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    steps: int,
    lr: float,
    weight_decay: float = 0.01,
    eval_interval: int = 20,
    max_grad_norm: float = 1.0,
):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    logs: list[TrainLog] = []

    model.train()
    train_iter = iter(train_loader)
    pbar = tqdm(range(1, steps + 1), desc="training", leave=False)
    for step in pbar:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        if step % eval_interval == 0 or step == 1 or step == steps:
            val_loss = evaluate(model, val_loader, device)
            logs.append(TrainLog(step=step, train_loss=loss.item(), val_loss=val_loss))
            pbar.set_postfix(train=f"{loss.item():.4f}", val=f"{val_loss:.4f}")

    return logs
