# Effelsberg LPT Search

This repository hosts tools and scripts for processing and searching **long-period transient (LPT)** datasets from Effelsberg and other radio telescopes.

The aim is to develop a broader search pipeline, including data-processing utilities, candidate analysis tools, and scripts to facilitate the detection of LPTs.

## `lpt_predict.py` – LPT Pulse Arrival Time Predictor

This script predicts the topocentric pulse arrival times of a long-period transient during an observation using its rotational ephemeris from an ATNF/TEMPO-format `.par` file.

### Requirements

- Python 3
- NumPy
- Astropy (optional, but recommended for barycentric corrections)

Install the dependencies using:

```bash
pip install numpy astropy
```

### Usage

```bash
python lpt_predict.py <par_file> --mjd <MJD> --dur <SECONDS> [OPTIONS]
```

### Required Arguments

| Argument | Description |
| :--- | :--- |
| `par` | ATNF/TEMPO-format `.par` ephemeris file |
| `--mjd` | Observation start time in MJD (UTC) |
| `--dur` | Observation duration in seconds |

### Optional Arguments

| Argument | Description |
| :--- | :--- |
| `--freq` | Observing centre frequency in MHz (for dispersion delay) |
| `--dm` | DM in $\text{pc cm}^{-3}$ (defaults to DM from the `.par` file, or `0`) |
| `--site` | Observatory name: `MWA`, `ASKAP`, `PARKES`, `MEERKAT`, `GBT`, `FAST`, `CHIME`, `LOFAR`, `GMRT`, `VLA`, `EFFELSBERG` |
| `--lat` | Observatory latitude in degrees |
| `--lon` | Observatory longitude in degrees (east positive) |
| `--height` | Observatory height in metres (default: `0`) |
| `--ra` | Override source RA (`hh:mm:ss.s`) |
| `--dec` | Override source Dec (`+dd:mm:ss.s`) |
| `--no-bary` | Disable barycentric correction |
| `--no-binary` | Ignore binary parameters in the ephemeris |
| `--phase-offset` | Rotational phase at which a pulse arrives (default: `0` cycles) |
| `--pad` | Include pulses up to this many seconds outside the observation window |
| `--out` | Write predicted arrival times to a CSV file |

### Examples

1. **Predict pulse arrival times for an MWA observation:**

```bash
python lpt_predict.py source.par \
    --mjd 60500.123456 \
    --dur 3600 \
    --freq 154 \
    --site MWA
```

2. **Specify DM and observatory coordinates:**

```bash
python lpt_predict.py source.par \
    --mjd 60500.1 \
    --dur 7200 \
    --freq 1284 \
    --dm 57 \
    --lat -30.713 \
    --lon 21.443 \
    --height 1086 \
    --out toas.csv
```

3. **Disable barycentric and binary corrections:**

```bash
python lpt_predict.py source.par \
    --mjd 60500.1 \
    --dur 3600 \
    --freq 154 \
    --no-bary \
    --no-binary
```
