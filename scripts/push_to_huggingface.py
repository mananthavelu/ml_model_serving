"""
Script to push the trained model and preprocessor to Hugging Face Hub.
"""

from pathlib import Path
import joblib
import json
from huggingface_hub import create_repo, upload_file

from src.utils import get_logger, load_config, get_config_path

logger = get_logger(__name__)

# Load configuration
try:
    config = load_config(get_config_path())
    MODEL_ARTIFACTS_PATH = Path(config["mlflow"]["artifact_location"]).parent / "artifacts"
    MODEL_NAME = config["model"]["registry"]["model_name"]
    HF_REPO_ID = f"mananthavelu/{MODEL_NAME.lower().replace(' ', '-')}" # Replace with your Hugging Face username
except (FileNotFoundError, KeyError) as e:
    logger.error(f"Configuration error: {e}")
    raise

def push_to_huggingface():
    logger.info(f"Starting to push model to Hugging Face Hub: {HF_REPO_ID}")

    model_path = MODEL_ARTIFACTS_PATH / "housing_model.pkl"
    preprocessor_path = MODEL_ARTIFACTS_PATH / "preprocessor.pkl"
    config_path = Path("config/config.yaml")
    requirements_path = Path("requirements.txt")

    if not model_path.exists():
        logger.error(f"Model artifact not found at {model_path}. Please train the model first.")
        return
    if not preprocessor_path.exists():
        logger.error(f"Preprocessor artifact not found at {preprocessor_path}. Please process data and train model first.")
        return

    try:
        # 1. Create a repository
        logger.info(f"Creating/getting Hugging Face repository: {HF_REPO_ID}")
        create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True)
        logger.info("Repository created/retrieved successfully.")

        # 2. Upload model artifact
        logger.info(f"Uploading model: {model_path.name}")
        upload_file(
            path_or_fileobj=str(model_path),
            path_in_repo=f"model/{model_path.name}",
            repo_id=HF_REPO_ID,
        )
        logger.info("Model uploaded.")

        # 3. Upload preprocessor artifact
        logger.info(f"Uploading preprocessor: {preprocessor_path.name}")
        upload_file(
            path_or_fileobj=str(preprocessor_path),
            path_in_repo=f"model/{preprocessor_path.name}",
            repo_id=HF_REPO_ID,
        )
        logger.info("Preprocessor uploaded.")

        # 4. Upload config.yaml
        logger.info(f"Uploading config: {config_path.name}")
        upload_file(
            path_or_fileobj=str(config_path),
            path_in_repo=f"{config_path.name}",
            repo_id=HF_REPO_ID,
        )
        logger.info("Config uploaded.")

        # 5. Upload requirements.txt
        logger.info(f"Uploading requirements: {requirements_path.name}")
        upload_file(
            path_or_fileobj=str(requirements_path),
            path_in_repo=f"{requirements_path.name}",
            repo_id=HF_REPO_ID,
        )
        logger.info("Requirements uploaded.")

        # 6. Create a simple README.md for the Hugging Face repo
        readme_content = f"""
---
library_name: 'scikit-learn'
tags:
- regression
- tabular-data
- mlflow
---
# {MODEL_NAME}

This is a housing price prediction model trained as part of an MLOps project.

## Model Details

- **Model Type**: {config["model"]["type"]}
- **Features**: {config["features"]["numerical_features"] + config["features"]["categorical_features"]}
- **Target**: {config["features"]["target_column"]}

## How to use

This model can be loaded and used for inference. Example:

```python
import joblib
from huggingface_hub import hf_hub_download

# Download model and preprocessor
model_path = hf_hub_download(repo_id="{HF_REPO_ID}", filename="model/housing_model.pkl")
preprocessor_path = hf_hub_download(repo_id="{HF_REPO_ID}", filename="model/preprocessor.pkl")

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)

# Example prediction (replace with actual feature values)
# features = pd.DataFrame([{{ 'MedInc': 3.8, 'HouseAge': 25, 'AveRooms': 5, 'AveBedrms': 1, 'Population': 1000, 'AveOccup': 3, 'Latitude': 34, 'Longitude': -118 }}])
# preprocessed_features = preprocessor.preprocess(features, fit=False)
# prediction = model.predict(preprocessed_features)
# print(f"Predicted Price: {{prediction[0]}}")
```
"""
        readme_path = Path("README.md")
        readme_path.write_text(readme_content)

        upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=HF_REPO_ID,
        )
        logger.info("README.md uploaded.")

        logger.info(f"Model successfully pushed to Hugging Face Hub: https://huggingface.co/{HF_REPO_ID}")

    except Exception as e:
        logger.error(f"Failed to push model to Hugging Face Hub: {e}")
        raise

if __name__ == "__main__":
    push_to_huggingface()
