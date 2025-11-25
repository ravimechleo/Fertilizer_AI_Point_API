import pandas as pd
import joblib

# ZREAC reference values
ZREAC = {
    "Paddy": {"N": 120, "P": 60, "K": 40},
    "Maize": {"N": 100, "P": 50, "K": 25},
    "Cotton": {"N": 90,  "P": 45, "K": 30}
}

def calculate_fertilizer_recommendation(record, crop):
    """
    Generate fertilizer recommendation + English & Telugu advisories.
    """

    # Extract predicted/measured NPK
    N = record["N (kg/ha)_x"]
    P = record["P (kg/ha)_x"]
    K = record["K (kg/ha)_x"]

    if crop not in ZREAC:
        return {"error": f"Crop '{crop}' not supported"}

    req = ZREAC[crop]

    # GAP calculation
    N_gap = max(req["N"] - N, 0)
    P_gap = max(req["P"] - P, 0)
    K_gap = max(req["K"] - K, 0)

    # Convert to fertilizer doses
    urea = round(N_gap / 0.46, 2)
    dap  = round(P_gap / 0.46, 2)
    mop  = round(K_gap / 0.60, 2)

    # Advice Lists
    eng = []
    tel = []

    # -----------------------------
    # Organic Carbon (OC %) handling
    # -----------------------------
    if "OC (%)_x" in record:
        oc = record["OC (%)_x"]
    elif "OC (%)" in record:
        oc = record["OC (%)"]
    else:
        oc = None

    if oc is not None and oc < 0.5:
        eng.append("Apply 2–3 tons FYM/acre to improve organic carbon.")
        tel.append("సేంద్రీయ కార్బన్ పెంచడానికి ఎకరాకు 2–3 టన్నుల ఎఫ్‌వైఎం వేసండి.")

    # -----------------------------
    # pH handling
    # -----------------------------
    if "pH_x" in record:
        ph = record["pH_x"]
    elif "pH" in record:
        ph = record["pH"]
    else:
        ph = None

    if ph is not None and ph > 8:
        eng.append("Soil pH is high: reduce urea by 10% and apply gypsum.")
        tel.append("మట్టి pH ఎక్కువగా ఉంది: యూరియా 10% తగ్గించి జిప్సమ్ వేయండి.")

    # -----------------------------
    # NDVI stress analysis
    # -----------------------------
    if "NDVI" in record and record["NDVI"] < 0.3:
        eng.append("Low vegetation detected: irrigate before applying fertilizer.")
        tel.append("వృక్ష సంపద తక్కువగా ఉంది: ఎరువులు వేసే ముందు నీటిపారుదల చేయండి.")

    # Final output
    return {
        "Crop": crop,
        "Nitrogen_gap_kg_ha": round(N_gap, 2),
        "Phosphorus_gap_kg_ha": round(P_gap, 2),
        "Potassium_gap_kg_ha": round(K_gap, 2),
        "Urea_kg_per_acre": round(urea / 2.5, 2),
        "DAP_kg_per_acre": round(dap / 2.5, 2),
        "MOP_kg_per_acre": round(mop / 2.5, 2),

        # English + Telugu
        "Additional_advice": eng,
        "Advice_Telugu": tel
    }


def recommend_from_model(model_path, dataset_path, index, crop):
    """
    Loads ML model + dataset, predicts NPK, and gives advisory.
    """
    df = pd.read_csv(dataset_path)
    row = df.iloc[index].copy()  # avoid SettingWithCopyWarning

    model = joblib.load(model_path)

    # Satellite features required for prediction
    feature_cols = [
        'NDVI','NDWI','EVI','SBI',
        'B2','B3','B4','B5','B6','B7','B8','B8A',
        'B9','B10','B11','B12'
    ]

    # Predict NPK
    pred = model.predict(row[feature_cols].values.reshape(1, -1))[0]

    row["N (kg/ha)_x"] = pred[0]
    row["P (kg/ha)_x"] = pred[1]
    row["K (kg/ha)_x"] = pred[2]

    # Return final recommendation
    return calculate_fertilizer_recommendation(row, crop)
