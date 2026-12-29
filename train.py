"""Train DDSMNet on paired 256x256 change detection images."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import ChangeDataset
from main_model import ChangeDetection
from runtime import bce_dice, confusion, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Dataset root with train and val splits")
    parser.add_argument("--output", default="runs/ddsmnet")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weights", help="Optional DDSMNet state dict to fine tune")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(ChangeDataset(args.data, "train", augment=True),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(ChangeDataset(args.data, "val"), batch_size=args.batch_size,
                            num_workers=args.num_workers)
    model = ChangeDetection().to(args.device)
    if args.weights:
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for a, b, label, _ in train_loader:
            a, b, label = a.to(args.device), b.to(args.device), label.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(a, b)
            loss = bce_dice(outputs[0], label)
            if len(outputs) > 1:
                loss += 0.4 * sum(bce_dice(x, label) for x in outputs[1:]) / (len(outputs) - 1)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        counts = torch.zeros(4, dtype=torch.long)
        with torch.inference_mode():
            for a, b, label, _ in val_loader:
                prediction = model(a.to(args.device), b.to(args.device)).argmax(1)
                counts += confusion(prediction.cpu(), label)
        f1 = metrics(counts)["f1"]
        print(f"epoch {epoch}/{args.epochs} loss={total_loss / len(train_loader):.4f} val_f1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "val_f1": f1}, output / "best.pth")


if __name__ == "__main__":
    main()
