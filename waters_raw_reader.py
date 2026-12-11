r"""Minimal reader for Waters .raw folders (ctypes wrapper around MassLynxRaw.dll).

MassLynxRaw.dll is Waters software and is not distributed here. It is installed
with ProteoWizard (64-bit, Windows); this module looks for it under
%LOCALAPPDATA%\Apps\ProteoWizard*64-bit\ or takes its path as `dll`.

    r = WatersRaw("acquisition.raw")
    for i in range(r.n_scans()):
        mz, intensity = r.read_scan(i)      # one scan = one pixel, in raster order

`raw_to_arrays` returns the flat (m/z, intensity, pixel) arrays used by
organoid_peak_picking.py.
"""
import ctypes as C
import glob
import os
import numpy as np

_CANDIDATES = glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Apps\ProteoWizard*64-bit\MassLynxRaw.dll"))
SCAN, INFO = 1, 2  # MassLynxBaseType


class WatersRaw:
    def __init__(self, path, dll=None):
        dll = dll or sorted(_CANDIDATES)[-1]
        os.add_dll_directory(os.path.dirname(dll))
        self.L = C.CDLL(dll)
        self.path = str(path).encode("mbcs")
        self.scan = self._open(SCAN)
        self.info = self._open(INFO)

    def _check(self, code):
        if code:
            msg = C.c_char_p()
            self.L.getErrorMessage(C.c_int(code), C.byref(msg))
            raise RuntimeError(f"MassLynxRaw error {code}: {msg.value!r}")

    def _open(self, kind):
        h = C.c_void_p()
        self._check(self.L.createRawReaderFromPath(self.path, C.byref(h), C.c_int(kind)))
        return h

    def n_functions(self):
        n = C.c_uint()
        self._check(self.L.getFunctionCount(self.info, C.byref(n)))
        return n.value

    def n_scans(self, func=0):
        n = C.c_uint()
        self._check(self.L.getScanCount(self.info, C.c_int(func), C.byref(n)))
        return n.value

    def is_continuum(self, func=0):
        b = C.c_bool()
        self._check(self.L.isContinuum(self.info, C.c_int(func), C.byref(b)))
        return b.value

    def mass_range(self, func=0):
        lo, hi = C.c_float(), C.c_float()
        self._check(self.L.getAcquisitionMassRange(self.info, C.c_int(func), C.byref(lo), C.byref(hi)))
        return lo.value, hi.value

    def read_scan(self, i, func=0):
        pm, pi, n = C.POINTER(C.c_float)(), C.POINTER(C.c_float)(), C.c_int()
        self._check(self.L.readScan(self.scan, C.c_int(func), C.c_int(i), C.byref(pm), C.byref(pi), C.byref(n)))
        if n.value == 0:
            return np.empty(0, np.float32), np.empty(0, np.float32)
        return (np.ctypeslib.as_array(pm, (n.value,)).copy(), np.ctypeslib.as_array(pi, (n.value,)).copy())


def raw_to_arrays(path, mz_lo=0.0, mz_hi=np.inf, dll=None):
    """All non-zero data points between mz_lo and mz_hi as flat (mz, intensity, pixel) arrays."""
    r = WatersRaw(path, dll)
    mzs, ys, px = [], [], []
    for i in range(r.n_scans()):
        m, y = r.read_scan(i)
        a, b = np.searchsorted(m, (mz_lo, mz_hi))
        keep = y[a:b] > 0
        mzs.append(m[a:b][keep]); ys.append(y[a:b][keep]); px.append(np.full(keep.sum(), i, np.int64))
    return np.concatenate(mzs), np.concatenate(ys), np.concatenate(px)
