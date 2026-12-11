"""Axisymmetric heat-conduction model of continuous-wave mid-infrared ablation of a tissue section.

A stationary Gaussian beam (2.91 um) irradiates a tissue section on a 1 mm substrate. The heat equation in cylindrical coordinates (r, z),

    rho c dT/dt = (1/r) d/dr (k r dT/dr) + d/dz (k dT/dz) + mu I,

is solved by the finite-volume method. Light is attenuated by Beer-Lambert absorption in the
tissue that remains in each column and then in the substrate; the beam is focused on the
substrate surface and diverges away from it. Tissue that reaches the removal temperature
(225 degC) is replaced by air and no longer absorbs. Heat transfer to the surrounding air is
neglected: the top of the section and the underside of the substrate are insulated (zero flux).
The boundary 3 mm from the axis is held at 20 degC over the full depth; the axis is a line of
symmetry. (Versions before 11 Dec 2026 had a 2 mm layer of air below the substrate, its lower
face held at 20 degC; it carried about 5 % of the absorbed power on glass.)

Two solutions are provided:
  solve_steady     steady state, with the beam power raised from zero in equal steps and the
                   removal rule applied at each step (Fig. 2c and the substrate SI figure);
  solve_transient  time-dependent solution (backward Euler) after the beam is switched on at
                   full power, with temperatures recorded at chosen points (Fig. 2e).

Defaults are the tuned parameter set used in the paper (Methods, Table of simulation inputs):
the absorption coefficient of the section is 12 % (39 cm^-1) of the value calculated from FTIR,
the one adjusted input. Not modelled: vaporisation of water, the energy consumed by removal,
the ablation plume, temperature-dependent properties, beam motion, and heat loss to the
surrounding air.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

UM = 1e-6
T_AMBIENT_C = 20.0

# ---- tuned parameter set (named defaults) -------------------------------------------------
MU_TISSUE_FTIR = 0.140 * np.log(10) / 10e-6      # m^-1: absorbance 0.140 through a nominal 10 um section (322 cm^-1)
MU_SCALE_TUNED = 0.1198                          # adjusted to the onset of ablation with thickness (-> 39 cm^-1)
GLASS_ABSORBED = 0.295                           # fraction absorbed in 1 mm (65 % transmission, 4 % reflection per surface)


@dataclass(frozen=True)
class Material:
    k: float        # thermal conductivity, W m^-1 K^-1
    rho_c: float    # volumetric heat capacity, J m^-3 K^-1
    mu: float       # absorption coefficient at 2.91 um, m^-1


TISSUE = Material(k=0.51, rho_c=1046.0 * 3630.0, mu=MU_TISSUE_FTIR * MU_SCALE_TUNED)
GLASS = Material(k=1.0, rho_c=2500.0 * 880.0, mu=-np.log(1.0 - GLASS_ABSORBED) / 1e-3)
CAF2 = Material(k=9.71, rho_c=3180.0 * 854.0, mu=0.0)    # heat capacity used only by solve_transient (not used in the paper)
AIR = Material(k=0.026, rho_c=1.2e3, mu=0.0)        # fills removed tissue cells


@dataclass(frozen=True)
class Setup:
    d: float = 10.0 * UM              # section thickness (nominal)
    substrate: Material = GLASS
    tissue: Material = TISSUE
    power: float = 0.115              # W at the sample
    w: float = 5.25 * UM              # 1/e^2 radius at focus (10.5 um diameter)
    T_remove_C: float = 225.0         # removal temperature
    sub_thick: float = 1.0e-3         # substrate thickness; its underside is insulated
    n_tissue: float = 1.33            # refractive indices, used only for beam divergence
    n_sub: float = 1.5
    wavelength: float = 2.91 * UM
    # grid
    dr: float = 0.25 * UM             # radial cell size near the axis
    r_fine: float = 40.0 * UM         # extent of the fine radial cells
    R: float = 3.0e-3                 # outer radius
    grow_r: float = 1.08
    dz_sub0: float = 0.25 * UM
    grow_z: float = 1.12
    dz_tis_max: float = 0.25 * UM
    n_tis_min: int = 12


def _stretched(start, first, grow, end):
    edges, step = [start], first
    while edges[-1] < end:
        edges.append(edges[-1] + step)
        step *= grow
    return np.array(edges)


class _Grid:
    """Finite-volume grid, source term and conductance matrix for one Setup."""

    def __init__(self, s: Setup):
        self.s = s
        n_fine = int(round(s.r_fine / s.dr))
        self.re = np.concatenate([np.arange(n_fine + 1) * s.dr, _stretched(s.r_fine, s.dr * s.grow_r, s.grow_r, s.R)[1:]])
        self.drc = np.diff(self.re)
        self.area = np.pi * (self.re[1:] ** 2 - self.re[:-1] ** 2)
        z1 = _stretched(0.0, s.dz_sub0, s.grow_z, s.sub_thick)
        z1[-1] = s.sub_thick
        if z1[-1] - z1[-2] < 0.3 * (z1[-2] - z1[-3]):
            z1 = np.delete(z1, -2)
        zs = -z1[::-1]
        nt = max(s.n_tis_min, int(np.ceil(s.d / s.dz_tis_max)))
        self.ze = np.concatenate([zs, np.linspace(0.0, s.d, nt + 1)[1:]])
        self.zc = 0.5 * (self.ze[1:] + self.ze[:-1])
        self.dz = np.diff(self.ze)
        self.ns = len(zs) - 1                                   # substrate layers
        self.nr, self.nz = len(self.re) - 1, len(self.zc)
        self.vol = self.area[:, None] * self.dz[None, :]
        self.is_sub = np.zeros((self.nr, self.nz), bool)
        self.is_sub[:, : self.ns] = True
        self.tissue = ~self.is_sub                              # tissue still present

    def props(self):
        s = self.s
        k = np.where(self.is_sub, s.substrate.k, np.where(self.tissue, s.tissue.k, AIR.k))
        c = np.where(self.is_sub, s.substrate.rho_c, np.where(self.tissue, s.tissue.rho_c, AIR.rho_c))
        mu = np.where(self.is_sub, s.substrate.mu, np.where(self.tissue, s.tissue.mu, 0.0))
        return k, c * self.vol, mu

    def source(self, power):
        """Absorbed power per cell (W)."""
        s = self.s
        _, _, mu = self.props()
        tau = mu * self.dz[None, :]
        t_tis = tau[:, self.ns:]
        above = np.cumsum(t_tis[:, ::-1], axis=1)[:, ::-1] - t_tis
        z_r = np.pi * s.w ** 2 / s.wavelength
        s_tis = -self.zc[self.ns:] / s.n_tissue                 # focus on the substrate surface
        s_sub = -self.zc[: self.ns] / s.n_sub
        wz = s.w * np.sqrt(1 + (np.concatenate([s_sub, s_tis]) / z_r) ** 2)
        g = np.exp(-2.0 * self.re[:, None] ** 2 / wz[None, :] ** 2)
        frac = g[:-1] - g[1:]
        Q = np.zeros((self.nr, self.nz))
        Q[:, self.ns:] = power * frac[:, self.ns:] * np.exp(-above) * (1.0 - np.exp(-t_tis))
        p_through = (power * frac[:, self.ns] * np.exp(-t_tis.sum(axis=1))).sum()
        if s.substrate.mu > 0:
            depth = -self.ze[1: self.ns + 1]
            layer = p_through * np.exp(-s.substrate.mu * depth) * (1 - np.exp(-s.substrate.mu * self.dz[: self.ns]))
            Q[:, : self.ns] = layer[None, :] * frac[:, : self.ns]
        return Q

    def conductance(self, k):
        nr, nz = self.nr, self.nz
        idx = np.arange(nr * nz).reshape(nr, nz)
        Gr = 2 * np.pi * self.re[1:-1, None] * self.dz[None, :] / (
            self.drc[:-1, None] / (2 * k[:-1]) + self.drc[1:, None] / (2 * k[1:]))
        Gz = self.area[:, None] / (self.dz[None, :-1] / (2 * k[:, :-1]) + self.dz[None, 1:] / (2 * k[:, 1:]))
        diag = np.zeros((nr, nz))
        diag[:-1] += Gr; diag[1:] += Gr
        diag[:, :-1] += Gz; diag[:, 1:] += Gz
        diag[-1] += 2 * np.pi * self.re[-1] * self.dz * k[-1] / (self.drc[-1] / 2)   # outer radius at ambient
        # top of the section and underside of the substrate: no term (insulated)
        a, b = idx[:-1].ravel(), idx[1:].ravel()
        c, d = idx[:, :-1].ravel(), idx[:, 1:].ravel()
        rows = np.concatenate([a, b, c, d, idx.ravel()])
        cols = np.concatenate([b, a, d, c, idx.ravel()])
        data = np.concatenate([-Gr.ravel(), -Gr.ravel(), -Gz.ravel(), -Gz.ravel(), diag.ravel()])
        return sp.csc_matrix((data, (rows, cols)), shape=(nr * nz, nr * nz))


def _result(g: _Grid, T_rise):
    return dict(r_edges_um=g.re / UM, z_edges_um=g.ze / UM, n_substrate_layers=g.ns,
                T_C=T_rise + T_AMBIENT_C, tissue_present=g.tissue.copy())


def solve_steady(d_um=10.0, substrate=GLASS, tissue=TISSUE, power_w=0.115, n_ramp=80, **setup):
    """Steady-state temperature field with tissue removal.

    The beam power is raised from zero to `power_w` in `n_ramp` equal steps. At each step the
    steady temperature is solved and tissue at or above the removal temperature is replaced
    by air, repeated until none remains. Each pass removes only the hotter half of the excess
    above the threshold, so a cell is not removed when removing its hotter neighbours would
    have cooled it.

    Returns a dict: r_edges_um (nr+1,), z_edges_um (nz+1,), n_substrate_layers, T_C (nr, nz)
    final temperature field in degC, tissue_present (nr, nz) bool. Cells with index
    >= n_substrate_layers along z are the section; z = 0 is the substrate surface.
    """
    s = Setup(d=d_um * UM, substrate=substrate, tissue=tissue, power=power_w,
              r_fine=(40.0 if d_um <= 25 else 70.0) * UM, **setup)
    g = _Grid(s)
    t_rem = s.T_remove_C - T_AMBIENT_C
    T = np.zeros((g.nr, g.nz))
    for step in range(1, n_ramp + 1):
        power = power_w * step / n_ramp
        for _ in range(2000):
            k, _, _ = g.props()
            T = splu(g.conductance(k)).solve(g.source(power).ravel()).reshape(g.nr, g.nz)
            hot = g.tissue & (T >= t_rem)
            if not hot.any():
                break
            excess = T[hot].max() - t_rem
            g.tissue &= ~(hot & (T >= t_rem + (0.5 * excess if excess > 0.5 else 0.0)))
    return _result(g, T)


def solve_transient(t_out_s, d_um=10.0, substrate=GLASS, tissue=TISSUE, power_w=0.115,
                    probes_um=((10.0, 9.9), (20.0, 9.9), (30.0, 9.9)), dt0=1e-7, overshoot=40.0, **setup):
    """Time-dependent solution after the beam is switched on at full power at t = 0.

    Backward-Euler time steps; the step is halved whenever newly removed tissue would overshoot
    the removal temperature by more than `overshoot` K. `probes_um` are (r, z) points in um
    (z above the substrate surface) whose temperature is recorded at each time in `t_out_s`.

    Returns a dict: t_s (n,), probe_T_C (n, n_probes) in degC, and the final field as in
    solve_steady.
    """
    s = Setup(d=d_um * UM, substrate=substrate, tissue=tissue, power=power_w, **setup)
    g = _Grid(s)
    t_rem = s.T_remove_C - T_AMBIENT_C
    t_out = np.sort(np.asarray(t_out_s, float))
    rc = 0.5 * (g.re[1:] + g.re[:-1])
    pidx = [(int(np.argmin(abs(rc - r * UM))), int(np.argmin(abs(g.zc - z * UM)))) for r, z in probes_um]
    T = np.zeros((g.nr, g.nz))
    t, dt, rec = 0.0, dt0, []
    k, C, _ = g.props()
    A, Q = g.conductance(k), g.source(power_w)
    for t_next in t_out:
        while t < t_next * (1 - 1e-12):
            h = min(dt, t_next - t)
            Tn = splu((A + sp.diags((C / h).ravel())).tocsc()).solve((C / h * T + Q).ravel()).reshape(T.shape)
            hot = g.tissue & (Tn >= t_rem)
            if hot.any() and Tn[hot].max() > t_rem + overshoot and h > 2e-9:
                dt = h / 2
                continue
            T, t = Tn, t + h
            if hot.any():
                g.tissue &= ~hot
                T[hot] = t_rem
                k, C, _ = g.props()
                A, Q = g.conductance(k), g.source(power_w)
                dt = h
            else:
                dt = min(h * 1.4, max(0.15 * t, dt0))
        rec.append([T[i, j] + T_AMBIENT_C for i, j in pidx])
    out = _result(g, T)
    out.update(t_s=t_out, probe_T_C=np.array(rec))
    return out


def isotherm_full_width_um(result, T_C):
    """Full width (um) of the region of remaining tissue at or above T_C (any depth)."""
    ns = result["n_substrate_layers"]
    hot = np.where(result["tissue_present"][:, ns:], result["T_C"][:, ns:], -np.inf).max(axis=1) >= T_C
    return float(2 * result["r_edges_um"][1:][hot].max()) if hot.any() else 0.0


def removed_full_width_um(result):
    """Full width (um) of the region where any tissue was removed."""
    ns = result["n_substrate_layers"]
    gone = ~result["tissue_present"][:, ns:].all(axis=1)
    return float(2 * result["r_edges_um"][1:][gone].max()) if gone.any() else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Steady-state CW ablation model, tuned parameters.")
    ap.add_argument("--d-um", type=float, default=10.0, help="section thickness (um)")
    ap.add_argument("--substrate", choices=("glass", "caf2"), default="glass")
    a = ap.parse_args()
    res = solve_steady(a.d_um, substrate=GLASS if a.substrate == "glass" else CAF2)
    ns = res["n_substrate_layers"]
    print(f"{a.d_um:g} um section on {a.substrate}: "
          f"peak tissue temperature {np.where(res['tissue_present'][:, ns:], res['T_C'][:, ns:], -np.inf).max():.0f} degC, "
          f"removed region {removed_full_width_um(res):.1f} um wide, "
          f"100 degC region {isotherm_full_width_um(res, 100):.1f} um, 60 degC region {isotherm_full_width_um(res, 60):.1f} um")
