from src.soil_features import generate_features, load_soil_data
from src.satellite_merge import merge_soil_satellite
from src.model_train import train_model
from src.fertilizer_engine import recommend_from_model

if __name__ == "__main__":

    # ----------------------------------------
    # 1. LOAD & PROCESS SOIL DATA
    # ----------------------------------------
    print("Loading soil data...")
    df = load_soil_data("data/soil_health_dummy.csv")

    print("Generating features...")
    soil_out = generate_features(df)

    print("Saving output...")
    soil_out.to_csv("data/soil_features_output.csv", index=False)
    print("DONE! Output saved: data/soil_features_output.csv")

    # ----------------------------------------
    # 2. MERGE WITH SATELLITE DATA
    # ----------------------------------------
    print("Merging satellite features...")
    merge_soil_satellite(
        "data/soil_features_output.csv",
        "data/satellite_features.csv",
        "data/final_ml_dataset.csv"
    )
    print("Final dataset ready: data/final_ml_dataset.csv")

    # ----------------------------------------
    # 3. TRAIN NUTRIENT PREDICTION MODEL
    # ----------------------------------------
    print("Training nutrient prediction model...")
    train_model(
        "data/final_ml_dataset.csv",
        "models/nutrient_model.pkl"
    )

    # ----------------------------------------
    # 4. TEST FERTILIZER RECOMMENDATION
    # ----------------------------------------
    print("Testing fertilizer recommendation...")
    rec = recommend_from_model(
        "models/nutrient_model.pkl",
        "data/final_ml_dataset.csv",
        index=0,
        crop="Paddy"
    )

    print("\n=== FERTILIZER RECOMMENDATION ===")
    print(rec)
