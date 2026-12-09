import argparse
import os
import time
import shutil
import random
from pathlib import Path
import numpy as np
import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ConditionalUNet
from flow_matching import flow_matching_loss


def main():
    parser = argparse.ArgumentParser(description="Train conditional flow matching on MNIST")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Resume only a trusted checkpoint")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_dataset = datasets.MNIST(root=str(args.data), train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    model = ConditionalUNet().to(device)
    SAVE_DIR = args.output
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    EPOCHS = args.epochs
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 1e-4
    SAVE_EVERY = 5

    LATEST_PATH = SAVE_DIR / "checkpoint_latest.pt"
    FINAL_PATH = SAVE_DIR / "conditional_unet_mnist.pt"

    # Le modèle et le DataLoader viennent des cellules précédentes.
    assert isinstance(model, ConditionalUNet)
    assert len(train_loader.dataset) == 60_000

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    start_epoch = 0
    loss_history = []


    # ------------------------------------------------------------
    # 2. Sauvegarde sécurisée
    # ------------------------------------------------------------

    def save_checkpoint(epoch, history):
        """
        Sauvegarde les informations nécessaires pour reprendre.

        Écriture dans un fichier temporaire, puis remplacement
        du checkpoint précédent après écriture complète.
        """

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss_history": list(history),
            "learning_rate": LEARNING_RATE,
            "total_epochs": EPOCHS,
            "architecture": "ConditionalUNet",
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }

        if torch.cuda.is_available():
            checkpoint["cuda_rng_states"] = (
                torch.cuda.get_rng_state_all()
            )

        temporary_path = SAVE_DIR / "checkpoint_latest.tmp"

        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, LATEST_PATH)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        # Copies indépendantes toutes les 5 époques.
        if epoch % SAVE_EVERY == 0:
            milestone_path = (
                SAVE_DIR / f"checkpoint_epoch_{epoch:02d}.pt"
            )

            temporary_milestone = SAVE_DIR / "milestone.tmp"

            try:
                shutil.copyfile(LATEST_PATH, temporary_milestone)
                os.replace(temporary_milestone, milestone_path)
            finally:
                if temporary_milestone.exists():
                    temporary_milestone.unlink()

            print(f"Checkpoint conservé : époque {epoch}")


    # ------------------------------------------------------------
    # 3. Reprise automatique
    # ------------------------------------------------------------

    if LATEST_PATH.exists() and not args.resume:
        raise FileExistsError("Checkpoint exists: use --resume or choose a new output directory.")

    if LATEST_PATH.exists():

        print("Checkpoint existant détecté.")

        # Charger uniquement un checkpoint créé par notre projet.
        checkpoint = torch.load(
            LATEST_PATH,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]
        if start_epoch > EPOCHS:
            raise ValueError("Requested epochs below checkpoint epoch")
        loss_history = list(checkpoint["loss_history"])

        # Restaurer l'état des générateurs aléatoires.
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(
                checkpoint["torch_rng_state"].cpu()
            )

        if "numpy_rng_state" in checkpoint:
            np.random.set_state(
                checkpoint["numpy_rng_state"]
            )

        if "python_rng_state" in checkpoint:
            random.setstate(
                checkpoint["python_rng_state"]
            )

        if (
            torch.cuda.is_available()
            and "cuda_rng_states" in checkpoint
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_states"]
            )

        print(f"Reprise depuis l'époque {start_epoch}.")

    else:
        print("Aucun checkpoint : nouvel entraînement.")


    # ------------------------------------------------------------
    # 4. Boucle d'entraînement
    # ------------------------------------------------------------

    start_time = time.time()

    print("\nConfiguration :")
    print("Device :", device)
    print("Époques prévues :", EPOCHS)
    print("Batch size :", train_loader.batch_size)
    print("Learning rate :", LEARNING_RATE)
    print("Dossier :", SAVE_DIR)

    for epoch in range(start_epoch, EPOCHS):

        model.train()
        running_loss = 0.0
        processed_samples = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for images, labels in progress:

            images = images.to(
                device, non_blocking=True
            )
            labels = labels.to(
                device, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            # Perte du Flow Matching conditionnel.
            loss = flow_matching_loss(
                model, images, labels
            )

            loss.backward()

            # Stabilisation des gradients.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            batch_size = images.size(0)

            running_loss += loss.item() * batch_size
            processed_samples += batch_size

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        # Moyenne sur les images de l'époque.
        epoch_loss = running_loss / processed_samples
        loss_history.append(epoch_loss)

        print(
            f"Époque {epoch + 1:02d}/{EPOCHS} "
            f"| Loss moyenne : {epoch_loss:.5f}",
            flush=True
        )

        # Sauvegarde à chaque fin d'époque.
        save_checkpoint(epoch + 1, loss_history)

        print("Sauvegarde Drive : OK", flush=True)


    # ------------------------------------------------------------
    # 5. Sauvegarde finale
    # ------------------------------------------------------------

    temporary_final = SAVE_DIR / "final_weights.tmp"

    torch.save(model.state_dict(), temporary_final)
    os.replace(temporary_final, FINAL_PATH)

    duration = (time.time() - start_time) / 60

    print("\n===================================")
    print("ENTRAÎNEMENT TERMINÉ")
    print("===================================")
    print("Époques :", EPOCHS)
    print("Dernière loss :", round(loss_history[-1], 5))
    print("Durée de cette session :", round(duration, 2), "min")
    print("Poids définitifs :", FINAL_PATH)
    print("Checkpoints :", SAVE_DIR)


if __name__ == "__main__":
    main()
