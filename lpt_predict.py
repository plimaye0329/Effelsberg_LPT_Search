#!/usr/bin/env python3
"""
lpt_predict.py - Predict pulse arrival times of a long-period transient (LPT)
from an ATNF/TEMPO-format .par ephemeris (including binary parameters).
"""

import argparse
import sys
import numpy as np

DM_CONST = 4.148808e3            # s MHz^2 pc^-1 cm^3
TDB_MINUS_UTC_FALLBACK = 69.184  # s, used only if astropy is unavailable
L = np.longdouble

SITES = {  # name: (lat_deg, lon_deg_east, height_m), approximate
    "MWA": (-26.7033, 116.6708, 377.0),
    "ASKAP": (-26.6970, 116.6310, 377.0),
    "PARKES": (-32.9984, 148.2636, 415.0),
    "MEERKAT": (-30.7130, 21.4430, 1086.0),
    "GBT": (38.4331, -79.8398, 807.0),
    "FAST": (25.6529, 106.8566, 1110.0),
    "CHIME": (49.3208, -119.6236, 545.0),
    "LOFAR": (52.9088, 6.8675, 50.0),
    "GMRT": (19.0965, 74.0497, 650.0),
    "VLA": (34.0784, -107.6184, 2124.0),
    "EFFELSBERG": (50.5247, 6.8836, 319.0),
}

DESCRIPTION = """\
Predict the topocentric times of arrival (TOAs, in seconds since the start of
your observation) of a long-period transient, using the spin parameters
(F0/F1/F2 or P0/P1) and PEPOCH from an ATNF-format .par file.

Corrections applied:
  * Spin model:  phase = F0*dt + F1*dt^2/2 + F2*dt^3/6  (dt = pulsar-frame
    time since PEPOCH)
  * Dispersion:  delay = 4148.808 * DM / f_MHz^2 s   (needs --freq)
  * Barycentric (Roemer + Einstein) correction: needs astropy, the source
    position (RAJ/DECJ or --ra/--dec) and the observatory
    (--site or --lat/--lon/--height)
  * Binary Roemer delay if the par file has a BINARY section
    (ELL1/ELL1H/ELL1k, or BT/DD/DDS/DDH/DDGR/DDK/T2). Use --no-binary to
    disable.
Not modelled: Shapiro delay, Einstein (GAMMA) delay, A1DOT, DD inverse-delay
terms (all typically <~ms-level for LPT purposes).

Assumptions: --mjd is UTC at the observatory; PEPOCH, T0, TASC are TDB;
pulses arrive at integer rotational phase (see --phase-offset).
"""

EPILOG = """\
Examples:
  lpt_predict.py src.par --mjd 60500.123456 --dur 3600 --freq 154 --site MWA
  lpt_predict.py src.par --mjd 60500.1 --dur 7200 --freq 1284 --dm 57 \\
                 --lat -30.713 --lon 21.443 --height 1086 --out toas.csv
  lpt_predict.py src.par --mjd 60500.1 --dur 3600 --freq 154 --no-bary --no-binary
"""


def pfloat(s):
    return float(s.replace("D", "E").replace("d", "e"))


def parse_par(fn):
    par = {}
    with open(fn) as f:
        for line in f:
            tok = line.split()
            if len(tok) < 2 or tok[0].startswith("#"):
                continue
            key, val = tok[0].upper(), tok[1]
            err = None
            if len(tok) >= 4:
                try:
                    err = pfloat(tok[3])
                except ValueError:
                    pass
            elif len(tok) == 3 and tok[2] not in ("0", "1"):
                try:
                    err = pfloat(tok[2])
                except ValueError:
                    pass
            par[key] = (val, err)
    return par


def getnum(par, *keys, default=None):
    for k in keys:
        if k in par:
            try:
                return pfloat(par[k][0]), par[k][1]
            except ValueError:
                continue
    return default, None


def num(par, *keys, default=0.0):
    v = getnum(par, *keys)[0]
    return default if v is None else v


def make_binary(par, pepoch):
    """Return (delay_function(dt_seconds_since_PEPOCH), max_abs_delay, description)
    or None if the par file has no (usable) binary model."""
    model = par.get("BINARY", (None,))[0]
    if model is None:
        return None
    model = model.upper()

    # orbital period
    fb0 = getnum(par, "FB0")[0]
    pb = getnum(par, "PB")[0]
    if fb0:
        pb_s = L(1.0) / L(fb0)
        pb_d = float(pb_s) / 86400.0
    elif pb:
        pb_d = pb
        pb_s = L(pb) * L(86400)
    else:
        print(f"# WARNING: BINARY {model} given but no PB/FB0 -> binary ignored.")
        return None
    pbdot = num(par, "PBDOT")
    if abs(pbdot) > 1e-7:      # TEMPO convention: values > 1e-7 are in 1e-12
        pbdot *= 1e-12
    x = num(par, "A1")
    if x == 0.0:
        print("# WARNING: A1 missing/zero -> binary delay is zero.")

    if model.startswith("ELL1"):
        tref = getnum(par, "TASC")[0]
        if tref is None:
            print("# WARNING: ELL1 model but no TASC -> binary ignored.")
            return None
        e1, e2 = num(par, "EPS1"), num(par, "EPS2")
        ecc = float(np.hypot(e1, e2))
        kind = "ELL1"
    else:
        tref = getnum(par, "T0")[0]
        if tref is None:
            print(f"# WARNING: BINARY {model} but no T0 -> binary ignored.")
            return None
        ecc = num(par, "ECC", "E")
        om0 = num(par, "OM")               # deg
        omdot = num(par, "OMDOT")          # deg/yr
        kind = "KEPLER"

    offs = (L(pepoch) - L(tref)) * L(86400)

    def delay(dt):
        ts = offs + L(dt)                     # s since T0/TASC
        n = ts / pb_s
        orbits = n - L(0.5) * L(pbdot) * n * n
        frac = float(orbits - np.floor(orbits))
        M = 2.0 * np.pi * frac
        if kind == "ELL1":
            return x * (np.sin(M) + 0.5 * (e2 * np.sin(2 * M) - e1 * np.cos(2 * M)))
        E = M + ecc * np.sin(M)
        for _ in range(50):
            dE = (M - E + ecc * np.sin(E)) / (1.0 - ecc * np.cos(E))
            E += dE
            if abs(dE) < 1e-13:
                break
        om = np.radians(om0 + omdot * float(ts) / (365.25 * 86400.0))
        return x * ((np.cos(E) - ecc) * np.sin(om) +
                    np.sqrt(1 - ecc**2) * np.sin(E) * np.cos(om))

    desc = (f"{model}: PB = {pb_d:.8f} d, A1 = {x:g} lt-s, ecc = {ecc:g}, "
            f"PBDOT = {pbdot:g}")
    return delay, abs(x) * (1 + ecc) * 1.01 + 1e-3, desc


def main():
    ap = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("par", help="ATNF-format .par file")
    ap.add_argument("--mjd", type=float, required=True, help="observation start MJD (UTC)")
    ap.add_argument("--dur", type=float, required=True, help="observation duration (s)")
    ap.add_argument("--freq", type=float, default=None,
                    help="observing centre frequency in MHz (for DM delay)")
    ap.add_argument("--dm", type=float, default=None,
                    help="DM in pc/cm^3 (default: DM from par file, else 0)")
    ap.add_argument("--site", type=str, default=None,
                    help="observatory: " + ", ".join(sorted(SITES)))
    ap.add_argument("--lat", type=float, help="site latitude (deg)")
    ap.add_argument("--lon", type=float, help="site longitude (deg, east positive)")
    ap.add_argument("--height", type=float, default=0.0, help="site height (m)")
    ap.add_argument("--ra", type=str, help="override RA (hh:mm:ss.s)")
    ap.add_argument("--dec", type=str, help="override Dec (+dd:mm:ss.s)")
    ap.add_argument("--no-bary", action="store_true", help="skip barycentric correction")
    ap.add_argument("--no-binary", action="store_true", help="ignore binary parameters")
    ap.add_argument("--phase-offset", type=float, default=0.0,
                    help="pulse arrives at this rotational phase (cycles, default 0)")
    ap.add_argument("--pad", type=float, default=0.0,
                    help="also list pulses up to PAD s outside the window")
    ap.add_argument("--out", type=str, help="write results to this CSV file")
    a = ap.parse_args()

    par = parse_par(a.par)

    # ---- spin parameters
    F0, F0err = getnum(par, "F0", "F")
    F1 = num(par, "F1", default=0.0)
    F2 = num(par, "F2", default=0.0)
    if F0 is None:
        P0 = getnum(par, "P0", "P")[0]
        if P0 is None:
            sys.exit("ERROR: no F0 or P0 in par file.")
        P1 = num(par, "P1", "PD", default=0.0)
        F0 = 1.0 / P0
        F1 = -P1 / P0**2
    pepoch = getnum(par, "PEPOCH")[0]
    if pepoch is None:
        sys.exit("ERROR: no PEPOCH in par file.")
    if F0 <= 0:
        sys.exit("ERROR: F0 must be positive.")

    name = par.get("PSRJ", par.get("PSR", par.get("NAME", ("unknown", None))))[0]
    print(f"# Source: {name}")
    print(f"# F0 = {F0!r} Hz (P = {1/F0:.6f} s), F1 = {F1:g}, F2 = {F2:g}, PEPOCH = {pepoch}")

    # ---- binary
    binary = None if a.no_binary else make_binary(par, pepoch)
    if binary:
        bdelay, bmax, bdesc = binary
        print(f"# Binary model: {bdesc}")
    else:
        bdelay, bmax = (lambda dt: 0.0), 0.0
        if "BINARY" in par and a.no_binary:
            print("# NOTE: binary parameters present but ignored (--no-binary).")

    # ---- DM delay
    dm = a.dm if a.dm is not None else num(par, "DM", default=0.0)
    if a.freq is not None and dm:
        dm_delay = DM_CONST * dm / a.freq**2
        print(f"# DM = {dm} at {a.freq} MHz -> dispersion delay = {dm_delay:.3f} s")
    else:
        dm_delay = 0.0
        if dm:
            print("# WARNING: DM known but --freq not given; assuming infinite frequency "
                  "(no dispersion delay). Predicted TOAs will be early!")

    # ---- barycentric setup
    use_astropy = False
    coord = loc = None
    if not a.no_bary:
        try:
            import astropy.units as u
            from astropy.coordinates import SkyCoord, EarthLocation
            from astropy.time import Time, TimeDelta
            use_astropy = True
        except ImportError:
            print("# WARNING: astropy not installed -> no barycentric correction "
                  "(errors up to ~500 s!). pip install astropy")
    if use_astropy:
        ra = a.ra or par.get("RAJ", (None,))[0]
        dec = a.dec or par.get("DECJ", (None,))[0]
        lat = None
        if a.site:
            key = a.site.upper()
            if key not in SITES:
                sys.exit(f"ERROR: unknown site '{a.site}'. Known: {', '.join(sorted(SITES))} "
                         f"(or use --lat/--lon/--height)")
            lat, lon, h = SITES[key]
        elif a.lat is not None and a.lon is not None:
            lat, lon, h = a.lat, a.lon, a.height
        if ra is None or dec is None:
            print("# WARNING: no RAJ/DECJ (use --ra/--dec) -> no barycentric correction.")
            use_astropy = False
        elif lat is None:
            print("# WARNING: no observatory given (--site or --lat/--lon) -> "
                  "no barycentric correction.")
            use_astropy = False
        else:
            coord = SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
            loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, h * u.m)

    # ---- start time in TDB relative to PEPOCH
    if use_astropy:
        t0 = Time(a.mjd, format="mjd", scale="utc")
        tdb = t0.tdb
        start_tdb_mjd = L(tdb.jd1 - 2400000.5) + L(tdb.jd2)
    else:
        start_tdb_mjd = L(a.mjd) + L(TDB_MINUS_UTC_FALLBACK) / 86400
    C = (start_tdb_mjd - L(pepoch)) * L(86400)   # seconds from PEPOCH at obs start

    # ---- light-travel-time grid (t_bary = t_topo + ltt)
    margin = 1500.0
    grid = np.arange(-a.pad - margin, a.dur + a.pad + margin + 60.0, 60.0)
    if use_astropy:
        times = t0 + TimeDelta(grid, format="sec")
        ltt_grid = np.asarray(times.light_travel_time(coord, "barycentric",
                                                      location=loc).sec)
        print(f"# Barycentric correction applied: {ltt_grid.min():.2f} to "
              f"{ltt_grid.max():.2f} s")
    else:
        ltt_grid = np.zeros_like(grid)

    def ltt(t):
        return float(np.interp(t, grid, ltt_grid))

    def phase(dt):
        return L(F0) * dt + L(F1) * dt**2 / 2 + L(F2) * dt**3 / 6

    def freq(dt):
        return L(F0) + L(F1) * dt + L(F2) * dt**2 / 2

    # pulsar-frame dt bounds of the window (generous)
    dt_lo = C + L(-a.pad + ltt_grid.min() - dm_delay - bmax)
    dt_hi = C + L(a.dur + a.pad + ltt_grid.max() - dm_delay + bmax)
    k_min = int(np.ceil(phase(dt_lo) - L(a.phase_offset)))
    k_max = int(np.floor(phase(dt_hi) - L(a.phase_offset)))

    toas, ks = [], []
    for k in range(k_min, k_max + 1):
        target = L(k) + L(a.phase_offset)
        dt = dt_lo
        for _ in range(50):                         # solve for pulsar-frame dt
            step = (target - phase(dt)) / freq(dt)
            dt += step
            if abs(step) < 1e-9:
                break
        # pulsar frame -> barycentric (inf. freq.): x = dt - C + binary delay
        x = float(dt - C) + bdelay(dt)
        # barycentric -> topocentric at finite frequency: t = x - ltt + DM delay
        t = x
        for _ in range(5):
            t = x - ltt(t) + dm_delay
        if -a.pad <= t <= a.dur + a.pad:
            toas.append(t)
            ks.append(k)

    # ---- uncertainty from F0 error
    if F0err:
        dtmid = abs(float(C) + a.dur / 2)
        sig = F0err * dtmid / F0
        print(f"# Extrapolation from PEPOCH: {dtmid/86400:.1f} d; timing uncertainty "
              f"from sigma(F0) ~ {sig:.2f} s (F1 and binary errors not included)")
    else:
        print(f"# Extrapolation from PEPOCH: {abs(float(C))/86400:.1f} d "
              "(no F0 uncertainty in par file; prediction may drift)")

    # ---- output
    print(f"# Observation: MJD {a.mjd} (UTC), {a.dur} s; {len(toas)} pulse(s) expected\n")
    print(f"{'pulse#':>10} {'TOA_s':>14} {'MJD_UTC':>18}")
    rows = []
    for k, t in zip(ks, toas):
        mjd = a.mjd + t / 86400.0
        rows.append((k, t, mjd))
        print(f"{k:>10d} {t:>14.3f} {mjd:>18.9f}")
    if not toas:
        print("# No pulses expected in this window.")

    if a.out:
        with open(a.out, "w") as f:
            f.write("pulse_number,toa_s_since_start,mjd_utc\n")
            for k, t, m in rows:
                f.write(f"{k},{t:.6f},{m:.9f}\n")
        print(f"\n# Written to {a.out}")


if __name__ == "__main__":
    main()
