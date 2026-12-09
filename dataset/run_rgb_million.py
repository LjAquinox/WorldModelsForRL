"""Collecte d'un million de transitions RGB Breakout.

Répartition :
- PPO 0 pas : 200 000 transitions
- PPO 2 M : 300 000 transitions
- PPO 5 M : 500 000 transitions

Les lots sont indépendants pour permettre une reprise.
Chaque lot contient les images, actions, récompenses et fins d'épisode.
"""

from pathlib import Path
import subprocess
import sys
import time
import numpy as np

PROJECT = Path("/content/WorldModelsForRL")
CHECKPOINT_DIR = Path(
    "/content/drive/MyDrive/Breakout_PPO_V2/checkpoints"
)
OUTPUT_DIR = Path(
    "/content/drive/MyDrive/Breakout_Dataset_RGB/dataset_1million"
)

LOT_SIZE = 50_000

# checkpoint : nombre de lots
PLAN = [
    (0, 4),         # 200 000 transitions
    (2000384, 6),   # 300 000 transitions
    (5000192, 10),  # 500 000 transitions
]


def count_transitions(folder):
    """Compte les transitions présentes dans les fichiers du lot."""
    total = 0
    for path in sorted(folder.glob("segment_*.npz")):
        with np.load(path) as data:
            total += len(data["actions"])
    return total


def main():
    start = time.time()
    completed = 0

    for policy_step, num_lots in PLAN:
        checkpoint = CHECKPOINT_DIR / f"ppo_step_{policy_step}.pt"

        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        for lot in range(num_lots):
            output = (
                OUTPUT_DIR
                / f"ppo_{policy_step}"
                / f"lot_{lot:02d}"
            )

            # Ne jamais écraser un lot existant.
            if output.exists() and any(output.iterdir()):
                n = count_transitions(output)

                if n == LOT_SIZE:
                    print(f"Lot déjà présent : {output}", flush=True)
                    completed += n
                    continue

                raise RuntimeError(
                    f"Lot incomplet : {output} ({n} transitions). "
                    "Vérifier avant de relancer."
                )

            print(
                f"\nPPO {policy_step} | Lot {lot+1}/{num_lots}",
                flush=True
            )

            subprocess.run([
                sys.executable,
                str(PROJECT / "dataset" / "collect_dataset_v3_rgb.py"),
                "--checkpoint", str(checkpoint),
                "--output", str(output),
                "--transitions", str(LOT_SIZE),
                "--segment-size", "1000",
                "--seed", str(1000 + policy_step + lot),
                "--device", "cpu",
            ], cwd=PROJECT, check=True)

            n = count_transitions(output)

            if n != LOT_SIZE:
                raise RuntimeError(
                    f"Lot incorrect : {n} transitions"
                )

            completed += n

            print(
                f"PROGRESSION : {completed:,}/1 000 000",
                flush=True
            )

    duration = time.time() - start

    print("\nCOLLECTE TERMINEE", flush=True)
    print("Transitions :", completed, flush=True)
    print("Durée :", round(duration / 60, 2), "minutes", flush=True)


if __name__ == "__main__":
    main()
