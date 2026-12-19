
from pathlib import Path
import json
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

print("=" * 55)
print("FRAUDSHIELD - MODEL ARTIFACT VERIFICATION")
print("=" * 55)

# Check artifact files
for path in [MODEL_PATH, PREPROCESSOR_PATH, METADATA_PATH]:
    print(f"\nChecking: {path.name}")

    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")

    print("Status: FOUND")
    print(f"Size: {path.stat().st_size / (1024 * 1024):.2f} MB")

# Load model and preprocessor
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Load metadata
with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

# Validate
assert hasattr(model, "predict_proba"), "Model does not support predict_proba"
assert "threshold" in metadata, "Threshold missing from metadata"
assert "features" in metadata, "Features missing from metadata"

print("\n" + "=" * 55)
print("MODEL DETAILS")
print("=" * 55)

print("Model type:", type(model).__name__)
print("Preprocessor type:", type(preprocessor).__name__)
print("Threshold:", metadata["threshold"])
print("Features:", metadata["features"])

print("\n" + "=" * 55)
print("ALL REQUIRED ARTIFACTS VERIFIED SUCCESSFULLY!")
print("=" * 55)
