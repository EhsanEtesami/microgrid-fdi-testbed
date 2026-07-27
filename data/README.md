# Data

The full 14-day dataset (`Master_Microgrid_Spatial_Graph.csv`, ~1.8 GB,
1,209,600 rows) is **not stored in this Git repository** — it exceeds GitHub's
file-size limits and belongs in a citable data archive.

## Where to get it
- **Zenodo:** https://doi.org/10.5281/zenodo.21611373 (DOI `10.5281/zenodo.21611373`) — this is the citable copy.

## How to regenerate it locally (deterministic)
```bash
pip install -r ../requirements.txt
cd ../phase1_digital_twin
# ensure TEST_MODE = False inside the script, then:
python3 digital_twin_generator.py
```
The run is deterministic (fixed seed 42) and takes ~20 h on a laptop CPU.
It also writes `jacobian_matrix.npy` (the baseline measurement Jacobian H).

## Quick preview without the full file
A decimated sample (every 60th row, ~20k rows, a few MB) is enough to inspect
all 14-day patterns and can be committed to `validation/sample.csv`:
```bash
head -1 Master_Microgrid_Spatial_Graph.csv > ../validation/sample.csv
awk 'NR%60==2' Master_Microgrid_Spatial_Graph.csv >> ../validation/sample.csv
```

See `../docs/DATASHEET.md` for the full column dictionary and validation
results.
