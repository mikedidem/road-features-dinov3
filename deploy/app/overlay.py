import numpy as np

COLOURS = {0: (106, 76, 226), 1: (0, 184, 148), 2: (242, 166, 0), 3: (236, 70, 71)}
ALPHA = {0: 0.30, 1: 0.70, 2: 0.70, 3: 0.75}


def overlay(rgb: np.ndarray, classes: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32)
    for c, colour in COLOURS.items():
        m = classes == c
        out[m] = (1 - ALPHA[c]) * out[m] + ALPHA[c] * np.array(colour, np.float32)
    return out.astype(np.uint8)
