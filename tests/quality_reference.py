"""Independent NumPy formulas for aligned image quality checks."""
import numpy as np


def mse(a, b):
    d = np.subtract(a, b, dtype=np.float64)
    return float(np.mean(np.square(d, out=d)))


def box(x):
    for axis in (0, 1):
        shape = list(x.shape)
        shape[axis] += 1
        cs = np.empty(shape, dtype=float)
        if axis == 0:
            cs[0] = 0
            np.cumsum(x, axis=0, out=cs[1:])
        else:
            cs[:, 0] = 0
            np.cumsum(x, axis=1, out=cs[:, 1:])
        x = cs[7:] - cs[:-7] if axis == 0 else cs[:, 7:] - cs[:, :-7]
    return x / 49


def ssim(a, b, peak):
    x, y = a.astype(float), b.astype(float)
    mx, my = box(x), box(y)
    vx = (box(x*x) - mx*mx) * (49/48)
    vy = (box(y*y) - my*my) * (49/48)
    cov = (box(x*y) - mx*my) * (49/48)
    c1, c2 = (.01*peak)**2, (.03*peak)**2
    return float(np.mean(((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2))))


def seam(a, b):
    d = np.subtract(b, a, dtype=np.float64)
    if d.ndim == 3:
        d = d @ [.299, .587, .114] if d.shape[2] == 3 else d[..., 0]
    dx, dy = np.diff(d, axis=1), np.diff(d, axis=0)
    return dict(bias=d.mean(), mae=np.abs(d).mean(), rmse=np.sqrt((d*d).mean()),
                gradient_mae=(np.abs(dx).sum()+np.abs(dy).sum())/max(dx.size+dy.size, 1))
