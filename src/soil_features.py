import pandas as pd
import numpy as np

# -----------------------------------------------------------
# 1. Load Soil Data
# -----------------------------------------------------------
def load_soil_data(path):
    df = pd.read_csv(path)  # or read_excel(path)
    return df


# -----------------------------------------------------------
# 2. ZREAC / ICAR NPK Sufficiency Thresholds (kg/ha)
# -----------------------------------------------------------
N_THRESH = {"low": 0, "medium": 140, "high": 280}
P_THRESH = {"low": 0, "medium": 22,  "high": 56}
K_THRESH = {"low": 0, "medium": 140, "high": 330}

# Micro-nutrient thresholds (ppm)
ZN_THRESH = {"low": 0, "medium": 0.6, "high": 1.2}
B_THRESH  = {"low": 0, "medium": 0.5, "high": 1.0}
FE_THRESH = {"low": 0, "medium": 4,   "high": 8}
MN_THRESH = {"low": 0, "medium": 3,   "high": 6}


# -----------------------------------------------------------
# Helper to classify nutrient status
# -----------------------------------------------------------
def classify(value, thresh):
    if value < thresh["medium"]:
        return "Low"
    elif value < thresh["high"]:
        return "Medium"
    else:
        return "High"


# -----------------------------------------------------------
# 3. Normalize values (0–1 scale)
# -----------------------------------------------------------
def normalize(value, min_val, max_val):
    return np.clip((value - min_val) / (max_val - min_val), 0, 1)


# -----------------------------------------------------------
# 4. Crop Nutrient Requirement (ZREAC Standard Values)
# (kg/ha) — Can be expanded for any crop
# -----------------------------------------------------------
CROP_NPK_REQ = {
    "Paddy":      {"N": 150, "P": 40, "K": 40},
    "Maize":      {"N": 120, "P": 35, "K": 40},
    "Cotton":     {"N": 100, "P": 50, "K": 60},
    "Groundnut":  {"N": 20,  "P": 40, "K": 40},
    "Sugarcane":  {"N": 250, "P": 100, "K": 120},
    "Bengal Gram":{"N": 20,  "P": 40, "K": 20},
    "Red Gram":   {"N": 20,  "P": 50, "K": 25}
}


# -----------------------------------------------------------
# 5. Main Feature Engineering Function
# -----------------------------------------------------------
def generate_features(df):

    # CLASSIFY NUTRIENT STATUS (Low/Medium/High)
    df["N_Status"]  = df["N (kg/ha)"].apply(lambda x: classify(x, N_THRESH))
    df["P_Status"]  = df["P (kg/ha)"].apply(lambda x: classify(x, P_THRESH))
    df["K_Status"]  = df["K (kg/ha)"].apply(lambda x: classify(x, K_THRESH))

    df["Zn_Status"] = df["Zn (ppm)"].apply(lambda x: classify(x, ZN_THRESH))
    df["B_Status"]  = df["B (ppm)"].apply(lambda x: classify(x, B_THRESH))
    df["Fe_Status"] = df["Fe (ppm)"].apply(lambda x: classify(x, FE_THRESH))
    df["Mn_Status"] = df["Mn (ppm)"].apply(lambda x: classify(x, MN_THRESH))

    # NORMALIZED MACRO NUTRIENTS
    df["N_norm"] = df["N (kg/ha)"].apply(lambda x: normalize(x, 0, 300))
    df["P_norm"] = df["P (kg/ha)"].apply(lambda x: normalize(x, 0, 60))
    df["K_norm"] = df["K (kg/ha)"].apply(lambda x: normalize(x, 0, 350))

    # NORMALIZED MICRONUTRIENTS
    df["Zn_norm"] = df["Zn (ppm)"].apply(lambda x: normalize(x, 0, 1.5))
    df["B_norm"]  = df["B (ppm)"].apply(lambda x: normalize(x, 0, 1.2))
    df["Fe_norm"] = df["Fe (ppm)"].apply(lambda x: normalize(x, 0, 10))
    df["Mn_norm"] = df["Mn (ppm)"].apply(lambda x: normalize(x, 0, 8))

    # ORGANIC CARBON FACTOR (0–1 scale)
    df["OC_norm"] = df["OC (%)"].apply(lambda x: normalize(x, 0, 1.0))

    # MACRO SCORE
    df["Macro_Score"] = df[["N_norm", "P_norm", "K_norm"]].mean(axis=1)

    # MICRO SCORE
    df["Micro_Score"] = df[["Zn_norm", "B_norm", "Fe_norm", "Mn_norm"]].mean(axis=1)

    # SOIL HEALTH INDEX
    df["SHI"] = (0.6 * df["Macro_Score"] +
                 0.3 * df["Micro_Score"] +
                 0.1 * df["OC_norm"])

    # -----------------------------------------------------------
    # 6. ZREAC Based Fertilizer Requirement Gap
    # -----------------------------------------------------------
    req_N, req_P, req_K = [], [], []

    for i, row in df.iterrows():
        crop = row["Crop"]

        if crop not in CROP_NPK_REQ:
            req_N.append(None); req_P.append(None); req_K.append(None)
            continue

        # Required - Available = Gap
        req = CROP_NPK_REQ[crop]

        req_N.append(max(req["N"] - row["N (kg/ha)"], 0))
        req_P.append(max(req["P"] - row["P (kg/ha)"], 0))
        req_K.append(max(req["K"] - row["K (kg/ha)"], 0))

    df["N_Gap"] = req_N
    df["P_Gap"] = req_P
    df["K_Gap"] = req_K

    return df


# -----------------------------------------------------------
# 7. Example Usage
# -----------------------------------------------------------
if __name__ == "__main__":
    df = load_soil_data("soil_health_dummy.csv")
    df = generate_features(df)
    df.to_csv("soil_features_output.csv", index=False)
    print("Features generated successfully!")
