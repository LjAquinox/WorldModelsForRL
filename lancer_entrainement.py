
import os
import re
import sys
import time
import threading
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = Path("/content/drive_ppo_v2/MyDrive/Breakout_PPO_V2")
CHECKPOINTS = ROOT / "checkpoints"
VIDEOS = ROOT / "videos"
RESULTATS = ROOT / "resultats"

TOTAL_STEPS = 5_000_000
SAVE_EVERY = 50_000

VIDEO_TARGETS = [0] + list(
    range(500_000, TOTAL_STEPS + 1, 500_000)
)

for folder in [CHECKPOINTS, VIDEOS, RESULTATS]:
    folder.mkdir(parents=True, exist_ok=True)

def checkpoint_step(path):
    match = re.fullmatch(r"ppo_step_(\d+)\.pt", path.name)
    return int(match.group(1)) if match else None

def existing_checkpoints():
    result = []
    for path in CHECKPOINTS.glob("ppo_step_*.pt"):
        step = checkpoint_step(path)
        if step is not None and path.stat().st_size > 1000:
            result.append((step, path))
    return sorted(result)

# Reprise automatique, si des checkpoints existent déjà
available = existing_checkpoints()
resume = available[-1][1] if available else None

train_cmd = [
    sys.executable, "-u", str(PROJECT / "train_ppo_v2.py"),
    "--total-steps", str(TOTAL_STEPS),
    "--save-every", str(SAVE_EVERY),
    "--log-every", "20",
    "--output", str(CHECKPOINTS),
]

if resume:
    train_cmd += ["--resume", str(resume)]
    print("Reprise automatique depuis :", resume.name, flush=True)
else:
    print("Nouvel entraînement depuis zéro", flush=True)

stop_monitor = threading.Event()

def monitor_videos():
    # Évaluer périodiquement les checkpoints
    while True:
        try:
            available = existing_checkpoints()

            for target in VIDEO_TARGETS:
                marker = VIDEOS / f"video_done_{target}.txt"

                if marker.exists():
                    continue

                candidates = [
                    (step, path)
                    for step, path in available
                    if step >= target
                ]

                if not candidates:
                    continue

                step, checkpoint = candidates[0]

                print(
                    f"\nVIDÉO : palier {target:,}, "
                    f"checkpoint {step:,}",
                    flush=True
                )

                env = os.environ.copy()

                # Évaluation sur CPU pour réserver
                # le GPU à l'entraînement
                env["CUDA_VISIBLE_DEVICES"] = ""

                cmd = [
                    sys.executable, "-u",
                    str(PROJECT / "eval_ppo.py"),
                    "--checkpoint", str(checkpoint),
                    "--output", str(VIDEOS),
                    "--max-steps", "1500",
                ]

                result = subprocess.run(
                    cmd,
                    cwd=PROJECT,
                    env=env,
                    capture_output=True,
                    text=True
                )

                log_path = VIDEOS / f"evaluation_{target}.log"
                log_path.write_text(
                    result.stdout + "\n" + result.stderr,
                    encoding="utf-8"
                )

                if result.returncode == 0:
                    marker.write_text(
                        f"Palier : {target}\n"
                        f"Checkpoint : {step}\n"
                        f"Fichier : {checkpoint.name}\n"
                    )
                    print("Vidéo enregistrée :", step, flush=True)
                else:
                    print(
                        "Erreur vidéo :",
                        log_path,
                        flush=True
                    )

        except Exception as exc:
            print("Erreur surveillance vidéo :", exc, flush=True)

        if stop_monitor.is_set():
            break

        stop_monitor.wait(20)

monitor = threading.Thread(
    target=monitor_videos,
    daemon=False
)
monitor.start()

print("Démarrage de PPO V2 - 5 millions de pas", flush=True)

returncode = 1

try:
    with (RESULTATS / "entrainement.log").open(
        "a", encoding="utf-8"
    ) as log:

        process = subprocess.Popen(
            train_cmd,
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()

        returncode = process.wait()

finally:
    stop_monitor.set()
    monitor.join()

if returncode != 0:
    raise RuntimeError(
        f"Entraînement interrompu : code {returncode}"
    )

print(
    "Entraînement terminé. "
    "Checkpoints, métriques et vidéos sur Drive.",
    flush=True
)
