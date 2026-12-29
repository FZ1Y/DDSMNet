"""Predict a binary change mask from two images."""

import argparse

import numpy as np
from PIL import Image
import torch

from data import image_tensor
from runtime import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with Image.open(args.before) as image:
        original_size = image.size
    model = load_model(args.weights, args.device).eval()
    a = image_tensor(args.before).unsqueeze(0).to(args.device)
    b = image_tensor(args.after).unsqueeze(0).to(args.device)
    with torch.inference_mode():
        mask = model(a, b).argmax(1).squeeze(0).cpu().numpy().astype(np.uint8) * 255
    Image.fromarray(mask).resize(original_size, Image.Resampling.NEAREST).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
