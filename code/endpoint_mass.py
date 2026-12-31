"""Galerkin approximation of the equilibrium measure on [0,1] for log(1/r) + tau r^{-s}.

Densities are piecewise constant on a mesh graded towards both endpoints. The kernel is
averaged exactly over pairs of cells. Writes figure.pdf and output.txt next to this file.
Needs numpy and matplotlib.
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def solve(tau, s, cells=1200, grading=2.5):
    """Return mesh nodes and the mass of each cell of the discrete minimizer."""
    half = 0.5 * np.linspace(0, 1, cells // 2 + 1) ** grading
    nodes = np.concatenate([half, 1 - half[::-1][1:]])
    a, b = nodes[:-1], nodes[1:]
    w = b - a

    def second_antiderivative(r):
        r = np.abs(r)
        safe = np.where(r > 0, r, 1.0)
        return -0.5 * r * r * np.log(safe) + 0.75 * r * r + tau * r ** (2 - s) / ((1 - s) * (2 - s))

    H = second_antiderivative
    A = H(b[:, None] - a[None, :]) + H(a[:, None] - b[None, :])
    A -= H(a[:, None] - a[None, :]) + H(b[:, None] - b[None, :])
    A /= np.outer(w, w)
    x = np.linalg.solve(A, np.ones(len(w)))
    return nodes, x / x.sum()


def main():
    lines = []
    taus = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
    for s in (0.3, 2 / 3, 0.9):
        for tau in taus:
            nodes, mass = solve(tau, s)
            h = nodes[7:]
            F = np.cumsum(mass)[6:]
            D = np.sqrt(h / (1 + tau * h ** (-s)))
            ratio = F / D
            density = mass / np.diff(nodes)
            left = density[2 : len(density) // 2]
            rise = np.max(np.diff(left) / left[:-1])
            text = (
                f"s={s:.3f} tau={tau:g}: mass/D in [{ratio.min():.3f}, {ratio.max():.3f}], "
                f"smallest cell mass {mass.min():.1e}, largest relative increase of the density "
                f"on the left half {rise:.1e}"
            )
            if tau == 0:
                exact = 2 / np.pi * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
                text += f", largest error against the arcsine law {np.max(np.abs(F - exact)):.1e}"
            lines.append(text)
            print(text, flush=True)

    s = 2 / 3
    fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    styles = ["-", "--", "-.", ":", (0, (5, 1))]
    for tau, style in zip(taus, styles):
        nodes, mass = solve(tau, s)
        h = nodes[7:]
        F = np.cumsum(mass)[6:]
        keep = h <= 0.5
        D = np.sqrt(h / (1 + tau * h ** (-s)))
        label = r"$\tau=%g$" % tau
        left_ax.loglog(h[keep], F[keep], linestyle=style, color="black", linewidth=1, label=label)
        right_ax.semilogx(h[keep], (F / D)[keep], linestyle=style, color="black", linewidth=1)
    left_ax.set_xlabel(r"$h$")
    left_ax.set_ylabel(r"$\mu_\tau([0,h])$")
    right_ax.set_xlabel(r"$h$")
    right_ax.set_ylabel(r"$\mu_\tau([0,h])/D_\tau(h)$")
    right_ax.set_ylim(0, 1.6)
    left_ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figure.pdf"), metadata={"CreationDate": None})
    with open(os.path.join(HERE, "output.txt"), "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
