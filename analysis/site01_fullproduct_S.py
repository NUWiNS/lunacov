"""S-band served fraction over the FULL Site01 PGDA product with the BTS of the
10 km tile (its maximum), for the tile-extent sentence of the Discussion.

Same physics and budget as paper_margin_maps_10km.py (30 m / 2 m, EIRP 53 dBm,
Grx 2 dBi, SENS_DBM, rho 1.5, stride 2). Also recomputes the 10 km tile as a
sanity check (expected 18.7 %). Rows are split over worker processes.
Usage: python analysis/site01_fullproduct_S.py [n_workers] [dem.npz]
"""
import os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
from lunarcomms.geometry.horizon import los_mask_from_tx, diffraction_profile
from lunarcomms.propagation import two_ray, friis, diffraction
from lunarcomms.coverage.defaults import SENS_DBM

TIF = "data/dem/Site01/Site01_final_adj_5mpp_surf.tif"
F, HT, HR, EIRP, GRX, RHO, STRIDE = 2.5e9, 30.0, 2.0, 53.0, 2.0, 1.5, 2
G = {}


def _init(dem, px, tx, los):
    G.update(dem=dem, px=px, tx=tx, los=los)


def _row(i):
    dem, px, tx, los = G["dem"], G["px"], G["tx"], G["los"]
    tx_elev = dem[tx] + HT
    out = []
    for j in range(0, dem.shape[1], STRIDE):
        if np.isnan(dem[i, j]):
            continue
        if (i, j) == tx:
            out.append(EIRP + GRX - SENS_DBM)
            continue
        dh = float(np.hypot(i - tx[0], j - tx[1]) * px)
        d3d = float(np.hypot(dh, dem[i, j] + HR - tx_elev))
        if los[i, j]:
            pl = float(two_ray.path_loss_db(dh, HT, HR, F, RHO))
        else:
            pl = float(friis.fspl_db(d3d, F))
            h, d = diffraction_profile(dem, tx[0], tx[1], i, j, px)
            pl += float(diffraction.deygout_loss_db(h, d, HT, HR, F))
        out.append(friis.link_margin_db(friis.received_power_dbm(EIRP, pl, GRX), SENS_DBM))
    return out


def served(dem, px, tx, nproc, label):
    t = time.time()
    los = los_mask_from_tx(dem, px, tx[0], tx[1], HT, HR)
    print(f"{label}: LOS mask {time.time()-t:.0f}s", flush=True)
    with Pool(nproc, initializer=_init, initargs=(dem, px, tx, los)) as pool:
        rows = pool.map(_row, range(0, dem.shape[0], STRIDE), chunksize=4)
    m = np.array([v for r in rows for v in r])
    los_s = los[::STRIDE, ::STRIDE][np.isfinite(dem[::STRIDE, ::STRIDE])]
    print(f"{label}: shape {dem.shape}, {m.size} pixels, served {100*np.mean(m > 0):.2f}%, "
          f"LOS {100*np.mean(los_s):.2f}% ({time.time()-t:.0f}s)", flush=True)


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    if len(sys.argv) > 2:  # pre-extracted .npz (hosts without rasterio)
        z = np.load(sys.argv[2])
        tile, full, px, r0, c0 = z["tile"], z["full"], float(z["px"]), int(z["r0"]), int(z["c0"])
    else:
        from lunarcomms.io.pgda import load_dem
        tile, ttr, _ = load_dem(TIF, clip_extent_km=5.0)
        full, ftr, _ = load_dem(TIF)
        px = abs(ftr.a)
        r0 = int(round((ftr.f - ttr.f) / px))
        c0 = int(round((ttr.c - ftr.c) / px))
    ti = np.unravel_index(np.nanargmax(tile), tile.shape)
    tx_full = (int(ti[0]) + r0, int(ti[1]) + c0)
    assert abs(full[tx_full] - tile[ti]) < 1e-6, "BTS mapping mismatch"
    print(f"full {full.shape} ({full.shape[0]*px/1e3:.1f} km), tile {tile.shape}, "
          f"BTS tile {tuple(int(v) for v in ti)} -> full {tx_full}, elev {full[tx_full]:.1f} m",
          flush=True)
    served(tile, px, tuple(int(v) for v in ti), nproc, "10 km tile")
    served(full, px, tx_full, nproc, "full product")


if __name__ == "__main__":
    main()
