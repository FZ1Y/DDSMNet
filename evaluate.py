"""Evaluate a DDSMNet checkpoint on a paired dataset split."""

import argparse

import torch
from torch.utils.data import DataLoader

from data import ChangeDataset
from runtime import confusion, load_model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Dataset root with test/A, test/B and test/label")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    loader = DataLoader(ChangeDataset(args.data, args.split), batch_size=args.batch_size,
                        num_workers=args.num_workers)
    model = load_model(args.weights, args.device).eval()
    counts = torch.zeros(4, dtype=torch.long)
    with torch.inference_mode():
        for a, b, label, _ in loader:
            prediction = model(a.to(args.device), b.to(args.device)).argmax(1)
            counts += confusion(prediction.cpu(), label)
    for key, value in metrics(counts).items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
