"""Vérification d'une collecte RGB (structure, alignement, rewards, images).

Exemple : python verify_dataset_v3_rgb.py --dataset /content/drive/MyDrive/Breakout_Dataset_RGB/test_0
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    folder = Path(args.dataset)
    paths = sorted(folder.glob("segment_*.npz"))
    if not paths:
        raise FileNotFoundError(f"Aucun segment dans {folder}")
    total, errors, n_done = 0, 0, 0
    for path in paths:
        with np.load(path) as d:
            frames, actions = d["rgb_frames"], d["actions"]
            rew, raw = d["rewards"], d["raw_rewards"]
            done = d["terminated"] | d["truncated"]
            valid = (
                frames.ndim == 4 and frames.shape[1:] == (84, 84, 3)
                and frames.dtype == np.uint8
                and len(frames) == len(actions) + 1
                and len(rew) == len(raw) == len(actions) == len(done)
                and np.allclose(rew, np.sign(raw))
                and not np.any(done[:-1])
            )
            errors += int(not valid)
            total += len(actions)
            n_done += int(done.sum())
    print("Segments :", len(paths))
    print("Transitions :", total)
    print("Fins d'épisode :", n_done)
    print("Segments incorrects :", errors)
    if errors:
        raise RuntimeError("Échec des tests de structure")
    # Contrôle visuel : 4 frames et la cible si le premier segment le permet.
    from PIL import Image, ImageDraw
    with np.load(paths[0]) as d:
        frames = d["rgb_frames"]
        if len(frames) < 5:
            print("Premier segment trop court pour visualiser 4 images + cible")
            return
        samples = frames[:5]
    canvas = Image.new("RGB", (5 * 168, 210), "white")
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(samples):
        canvas.paste(Image.fromarray(frame).resize((168, 168)), (i * 168, 25))
        draw.text((i * 168 + 5, 5), (f"Contexte {i+1}" if i < 4 else "Cible"), fill="black")
    dest = folder / "verification_rgb.png"
    canvas.save(dest)
    print("Image de vérification :", dest)
    print("Validation : OK")


if __name__ == "__main__":
    main()
