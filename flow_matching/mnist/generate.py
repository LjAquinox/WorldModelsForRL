import argparse
from pathlib import Path
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import ConditionalUNet
from flow_matching import generate_conditional, generate_trajectory


def main():
    parser = argparse.ArgumentParser(description="Generate MNIST figures from trained weights")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional trusted training checkpoint for loss curve")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalUNet().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()
    RESULTS_DIR = args.output
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Générer 4 exemples de chaque chiffre 0 à 9
    generation_labels = torch.arange(10, device=device).repeat(4)

    generated_images = generate_conditional(
        model,
        generation_labels,
        num_steps=100
    )

    # Affichage
    fig, axes = plt.subplots(4, 10, figsize=(15, 6))

    for i, ax in enumerate(axes.flat):
        ax.imshow(generated_images[i, 0].detach().cpu(), cmap="gray")
        ax.set_title(str(generation_labels[i].item()))
        ax.axis("off")

    plt.suptitle("Conditional Flow Matching — MNIST", fontsize=15)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "generated_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Images générées :", generated_images.shape)
    # Un exemple pour chaque classe
    labels = torch.arange(10, device=device)

    trajectory = generate_trajectory(
        model,
        labels,
        num_steps=100
    )

    # Visualisation
    times = [0, 0.25, 0.5, 0.75, 1.0]

    fig, axes = plt.subplots(10, 5, figsize=(8, 15))

    for i in range(10):
        for j in range(5):

            image = trajectory[j][i, 0]

            # Dénormalisation pour l'affichage
            image = (image.clamp(-1, 1) + 1) / 2

            axes[i, j].imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            axes[i, j].axis("off")

            if i == 0:
                axes[i, j].set_title(f"t = {times[j]}")

            if j == 0:
                axes[i, j].text(
                    -0.25, 0.5, str(i),
                    transform=axes[i, j].transAxes
                )

    plt.suptitle("Flow Matching — Generation Trajectories")
    plt.tight_layout()

    # Sauvegarde sur Google Drive
    fig.savefig(
        RESULTS_DIR / "generation_trajectory.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)
    # Générer 10 images différentes du chiffre 3
    labels_test = torch.full(
        (10,), 3,
        dtype=torch.long,
        device=device
    )

    images_test = generate_conditional(
        model,
        labels_test,
        num_steps=100
    )

    fig, axes = plt.subplots(1, 10, figsize=(15, 2))

    for i, ax in enumerate(axes):
        ax.imshow(
            images_test[i, 0].cpu(),
            cmap="gray",
            vmin=0,
            vmax=1
        )
        ax.axis("off")

    plt.suptitle("Diversité des générations — Classe 3")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "generation_diversity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    if args.checkpoint is not None:
        checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=False
        )

        loss_history = checkpoint["loss_history"]
        epochs = range(1, len(loss_history) + 1)

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            epochs,
            loss_history,
            color="royalblue",
            marker="o",
            markersize=4,
            linewidth=2
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Flow Matching Loss")
        ax.set_title("Conditional Flow Matching — Training Loss")
        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR / "training_loss.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)



if __name__ == "__main__":
    main()
