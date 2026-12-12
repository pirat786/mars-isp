"""NumPy phase correlation reference and synthetic periodic translations."""
import numpy as np


def shift(a, dx, dy):
    h, w = a.shape
    freq = dx*np.fft.fftfreq(w)[None, :] + dy*np.fft.fftfreq(h)[:, None]
    return np.fft.ifft2(np.fft.fft2(a)*np.exp(-2j*np.pi*freq)).real.astype(np.float32)


def correlate(a, b):
    h, w = a.shape
    cross = np.fft.rfft2(a-a.mean()).conj()*np.fft.rfft2(b-b.mean())
    cross[0, 0] = 0
    mag = abs(cross)
    z = np.divide(cross, mag, out=np.zeros_like(cross), where=mag > mag.max()*1e-8)
    corr = np.fft.irfft2(z, s=a.shape)
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    peak = corr[y, x]
    corr[np.ix_((y+np.arange(-2, 3)) % h, (x+np.arange(-2, 3)) % w)] = 0
    gap = float(peak-corr.max())
    if gap < 1e-6:
        return 0., 0., 0.
    rows = np.arange(-(h//6), h//6+1, (h+383)//384)
    cols = np.arange(0, w//6+1, (w+383)//384)
    u, v = np.meshgrid(cols/w, rows/h)
    band = z[np.ix_(rows, cols)]
    phase = np.angle(band)/(2*np.pi) + x*u + y*v
    p = np.round(phase)-phase
    mask = (abs(p) <= .22) & (abs(band) > .5)
    fit = np.linalg.lstsq(np.column_stack((u[mask], v[mask])), p[mask], rcond=None)[0]
    dx, dy = np.clip(fit, -.5, .5)
    return (x+dx+w/2) % w-w/2, (y+dy+h/2) % h-h/2, gap


def bilinear(a, dx, dy):
    """Spatial interpolation with periodic boundaries."""
    x0, y0 = int(np.floor(dx)), int(np.floor(dy))
    fx, fy = dx-x0, dy-y0
    base = np.roll(a, (y0, x0), axis=(0, 1))
    row = base*(1-fx) + np.roll(base, 1, axis=1)*fx
    return row*(1-fy) + np.roll(row, 1, axis=0)*fy
