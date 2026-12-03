import numpy as np


def naca4(code: str, n_points: int = 161) -> np.ndarray:
    """NACA 4-digit, open TE (-0.1015 coefficient), Selig order, cosine-spaced."""
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_points)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    if m == 0:
        yc = np.zeros_like(x)
    else:
        fore = x < p
        yc = np.where(fore, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
    # shortcut: thickness applied vertically (not normal to camber) so x stays in [0,1] and monotone near the LE
    zu, zl = yc + yt, yc - yt
    return np.column_stack([np.r_[x[::-1], x[1:]], np.r_[zu[::-1], zl[1:]]])
