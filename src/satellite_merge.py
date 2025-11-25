import pandas as pd

def merge_soil_satellite(soil_path, sat_path, out_path):
    soil = pd.read_csv(soil_path)
    sat  = pd.read_csv(sat_path)

    # Ensure SHC_ID exists in both files
    if "SHC_ID" not in soil.columns:
        raise ValueError("SHC_ID not found in soil file")
    if "SHC_ID" not in sat.columns:
        raise ValueError("SHC_ID not found in satellite file")

    merged = soil.merge(sat, on="SHC_ID", how="left")

    merged.to_csv(out_path, index=False)
    print("Merged file saved:", out_path)
