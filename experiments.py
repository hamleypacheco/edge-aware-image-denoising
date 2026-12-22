import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter
from project_2 import sparse, solveJacobi
from pathlib import Path

folder = Path(__file__).resolve().parent

files = [
    ("Image 1", folder / "gimmick.jpeg"),
    ("Image 2", folder / "semiramis.jpg")
]

tol = 1e-8
budget = 100

sigmas = [0.001, 0.05, 0.1, 0.2, 1, 200000]
taus = [0.001, 0.1, 1, 10, 100, 10000]


def experiment(C, F, parameters, name, variable):

    b = F.ravel()
    images = [C, F]
    titles = ["Clean", "Noisy"]

    print("\n", name, "-", variable, "experiment")
    print("Image dimensions:", F.shape)
    print("Clean mean:", np.mean(C))
    print("Noisy mean:", np.mean(F))
    print("Noisy MSE:", np.mean((F - C)**2))
    print()

    print(f"{'Tau':>10} {'Sigma':>10} {'Iterations':>12} "
          f"{'Residual':>12} {'Seconds':>10} "
          f"{'Converged':>10} {'MSE':>12} {'Mean':>12}")

    for tau, sigma in parameters:

        A = sparse(F, sigma, tau)

        start = perf_counter()

        u, steps, residual, converged, history = solveJacobi(
            A, b, tol, budget
        )

        seconds = perf_counter() - start

        U = u.reshape(F.shape)

        mse = np.mean((U - C)**2)
        intensity = np.mean(U)

        print(f"{tau:10g} {sigma:10g} {steps:12d} "
              f"{residual:12.4e} {seconds:10.4f} "
              f"{str(converged):>10} {mse:12.6f} "
              f"{intensity:12.6f}")

        images.append(U)

        status = "" if converged else "\nNot converged"

        titles.append(
            f"τ = {tau:g}\nσ = {sigma:g}{status}"
        )

        del A

    fig, axes = plt.subplots(
        2, 4, figsize=(16, 9),
        constrained_layout=True
    )

    axes = axes.ravel()

    for i in range(len(images)):

        picture = axes[i].imshow(
            images[i],
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        axes[i].set_title(titles[i])
        axes[i].axis("off")

    fig.colorbar(
        picture,
        ax=axes.tolist(),
        label="Pixel intensity",
        shrink=0.7
    )

    fig.suptitle(
        f"{name}: Effects of varying {variable}"
        f"\nJacobi iteration budget = {budget}"
    )

    fig.savefig(
        f"{name}_{variable}_experiment.png",
        dpi=200
    )


for name, path in files:

    album = plt.imread(path)

    C = np.mean(album[:, :, :3], axis=2)

    if np.issubdtype(album.dtype, np.integer):
        C = C / 255

    rng = np.random.default_rng(4107)

    F = np.clip(
        C + 0.08 * rng.standard_normal(C.shape),
        0, 1
    )

    sigma_parameters = [
        (10, sigma) for sigma in sigmas
    ]

    tau_parameters = [
        (tau, 0.1) for tau in taus
    ]

    experiment(C, F, sigma_parameters, name, "Sigma")

    experiment(C, F, tau_parameters, name, "Tau")

plt.show()
