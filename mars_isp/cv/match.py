"""Template matching (2D FFT + integral ZNCC and SAD)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from mars_isp._ffi import (
    _C_INT,
    _C_PTR,
    _C_SIZE,
    NativeUnavailableError,
    _alloc_out_buf,
    _isp_function,
)
from mars_isp.cv.filters import _parse_img

if TYPE_CHECKING:
    import numpy as np


def match_template(
    image: np.ndarray,
    template: np.ndarray,
    method: str = "zncc",
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Match ``template`` over ``image`` using ``zncc`` or ``sad``, returning ``(H - th + 1, W - tw + 1)`` float32 map."""
    import numpy as np

    m_id = {"sad": 0, "zncc": 1, "ncc": 1}.get(method)
    if m_id is None:
        raise ValueError(f"Unsupported match_template method: {method!r}")
    fn = _isp_function("mars_isp_match_template_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_INT))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_match_template_v1 is unavailable")
        return None
    p_im = _parse_img(image, dtypes=("uint8", "float32"), allowed_ch=(1, 3))
    p_tm = _parse_img(template, dtypes=("uint8", "float32"), allowed_ch=(1, 3))
    if p_im is None or p_tm is None or p_im[0].dtype != p_tm[0].dtype or p_im[3] != p_tm[3] or p_tm[1] > p_im[1] or p_tm[2] > p_im[2]:
        if strict:
            raise ValueError("Invalid image/template shapes or dtypes")
        return None
    im, iw, ih, ch = p_im
    tm, tw, th, _ = p_tm
    out_buf = _alloc_out_buf(out, (ih - th + 1, iw - tw + 1), np.float32, im, tm)
    rc = fn(im.ctypes.data, iw, ih, tm.ctypes.data, tw, th, ch, int(im.itemsize), out_buf.ctypes.data, m_id)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_match_template_v1 failed with status={rc}")
        return None
    return out_buf
