"""Effect of centimeter-scale regolith roughness on the coverage maps (camera-ready,
reviewer question on diffuse reflection at Ka-band).

The coverage maps use the smooth-surface Fresnel coefficient. Roughness only acts on
the LOS (two-ray) pixels, so NLOS margins are taken from the stored 10 km maps
(analysis/paper_margin_maps_10km.py) and the LOS pixels are recomputed with
    coherent only : |1 + rho_s Gamma (r1/r2) e^{-jk(r2-r1)}|^2           (lower bound)
    + diffuse     : coherent + (1 - rho_s^2)|Gamma|^2 (r1/r2)^2          (upper bound:
                    all incoherently scattered power assumed to reach the receiver)
with the Ament factor rho_s = exp[-2 (k sigma_h sin theta_g)^2].
sigma_h = 0 reproduces the stored maps exactly (checked below).
Usage: python analysis/roughness_coverage_sweep.py [figdata_dir]
"""
import os, sys
import numpy as np
from lunarcomms.propagation.two_ray import _geometry, _select_pol
from lunarcomms.regolith.dielectric import fresnel_coefficients
from lunarcomms.propagation.roughness import specular_factor
from lunarcomms.propagation.friis import fspl_db
from lunarcomms.coverage.defaults import SENS_DBM

DATA = sys.argv[1] if len(sys.argv) > 1 else "/Users/e.baena/lunar/lunacov-figdata"
C = 299792458.0
EIRP, GR, HT, HR = 53.0, 2.0, 30.0, 2.0
F = {"UHF": 0.442e9, "S": 2.5e9, "Ka": 27e9}
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)

for site in ("Site01", "Site04"):
    z = np.load(f"{DATA}/figs10/{site}_margin_10km.npz")
    dem, px, tx, los = z["dem"], float(z["px"]), tuple(z["tx"]), z["los"]
    ii, jj = np.mgrid[0:dem.shape[0]:2, 0:dem.shape[1]:2]
    valid = np.isfinite(z["S"][::2, ::2])
    d_all = np.hypot(ii - tx[0], jj - tx[1]) * px
    L = los[::2, ::2] & valid & (d_all > 0)          # LOS pixels, BTS pixel excluded
    d = d_all[L]
    for band, f in F.items():
        M = z[band][::2, ::2]
        fixed = np.sum((M > 0) & valid & ~L)         # NLOS (and BTS) pixels: unchanged
        r1, r2, th = _geometry(d, HT, HR)
        gv, gh = fresnel_coefficients(1.5, f / 1e9, th)
        g = _select_pol(gv, gh, "v")
        ph = (r1 / r2) * np.exp(-1j * (2 * np.pi * f / C) * (r2 - r1))
        chk = EIRP + GR - (fspl_db(r1, f) - 20 * np.log10(np.maximum(np.abs(1 + g * ph), 1e-6))) - SENS_DBM
        assert np.max(np.abs(chk - M[L])) < 1e-6, "sigma_h = 0 does not reproduce the stored map"
        for s in SIGMAS:
            rs = np.asarray(specular_factor(s, f, th)) if s else 1.0
            coh = np.abs(1 + rs * g * ph) ** 2
            dif = coh + (1 - rs ** 2) * np.abs(g) ** 2 * (r1 / r2) ** 2
            row = []
            for p in (coh, dif):
                m = EIRP + GR - (fspl_db(r1, f) - 10 * np.log10(np.maximum(p, 1e-12))) - SENS_DBM
                row.append((100 * (fixed + np.sum(m > 0)) / valid.sum(), 100 * np.mean(m > 0)))
            print(f"{site} {band:3s} sigma_h={100*s:3.1f} cm  coverage {row[0][0]:5.2f}% "
                  f"(+diffuse {row[1][0]:5.2f}%)  LOS served {row[0][1]:5.1f}% "
                  f"(+diffuse {row[1][1]:5.1f}%)")
