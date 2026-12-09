import torch


def flow_matching_loss(model, images, labels):
    """
    Calcule la perte du Conditional Flow Matching.

    Paramètres
    ----------
    model : nn.Module
        Réseau prédisant le champ de vitesse v_theta(x_t, t, y).
    images : Tensor (B, 1, 28, 28)
        Images MNIST normalisées dans [-1, 1].
    labels : Tensor (B,)
        Classes des chiffres, de 0 à 9.

    Retour
    ------
    loss : Tensor scalaire
        Erreur quadratique moyenne sur le champ de vitesse.
    """

    batch_size = images.shape[0]

    # 1. Échantillon initial : bruit gaussien.
    x0 = torch.randn_like(images)

    # 2. Échantillon final : véritable image MNIST.
    x1 = images

    # 3. Temps aléatoire pour chaque image du batch.
    t = torch.rand(
        batch_size,
        device=images.device,
        dtype=images.dtype
    )

    # Pour appliquer t à chaque pixel.
    t_view = t.reshape(batch_size, 1, 1, 1)

    # 4. Interpolation linéaire entre bruit et image.
    xt = (1.0 - t_view) * x0 + t_view * x1

    # 5. Vitesse cible de cette interpolation.
    target_velocity = x1 - x0

    # 6. Vitesse prédite par notre U-Net conditionnel.
    predicted_velocity = model(xt, t, labels)

    # 7. Erreur quadratique moyenne.
    loss = torch.nn.functional.mse_loss(
        predicted_velocity,
        target_velocity
    )

    return loss


@torch.no_grad()
def generate_conditional(model, labels, num_steps=100):
    """
    Génère des images MNIST conditionnées par leurs classes
    en intégrant le champ de vitesse avec la méthode d'Euler.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    device = next(model.parameters()).device
    model.eval()

    labels = labels.to(device)
    batch_size = labels.shape[0]

    # Point de départ : bruit gaussien
    x = torch.randn(batch_size, 1, 28, 28, device=device)

    dt = 1.0 / num_steps

    for step in range(num_steps):
        t = torch.full(
            (batch_size,),
            step * dt,
            device=device,
            dtype=x.dtype
        )

        velocity = model(x, t, labels)
        x = x + dt * velocity

    # Ramener grossièrement les valeurs dans [0, 1]
    x = x.clamp(-1, 1)
    x = (x + 1) / 2

    return x


@torch.no_grad()
def generate_trajectory(model, labels, num_steps=100):

    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    device = next(model.parameters()).device
    model.eval()
    labels = labels.to(device)
    batch_size = labels.shape[0]

    # Bruit gaussien initial
    x = torch.randn(
        batch_size, 1, 28, 28,
        device=device
    )

    dt = 1.0 / num_steps

    if num_steps % 4 != 0:
        raise ValueError("num_steps must be divisible by 4 for trajectories")

    # Instants à visualiser
    snapshot_steps = [
        0,
        num_steps // 4,
        num_steps // 2,
        3 * num_steps // 4,
        num_steps
    ]

    trajectory = [x.clone().cpu()]

    # Intégration d'Euler
    for step in range(num_steps):

        t = torch.full(
            (batch_size,),
            step * dt,
            device=device,
            dtype=x.dtype
        )

        velocity = model(x, t, labels)

        x = x + dt * velocity

        if step + 1 in snapshot_steps:
            trajectory.append(x.clone().cpu())

    return trajectory
