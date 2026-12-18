from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# breastCare-api/ (this file is breastCare-api/app/core/config.py)
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Every value can be overridden with a BREASTCARE_* variable or in .env."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_prefix="BREASTCARE_"
    )

    app_name: str = "BreastCare API"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: list[str] = ["http://localhost:5173"]  # Vite dev server
    model_path: Path = BASE_DIR / "models" / "breastcare_pipeline.joblib"
    quick_model_path: Path = BASE_DIR / "models" / "breastcare_quick_pipeline.joblib"
    metrics_path: Path = BASE_DIR / "models" / "breastcare_metrics.json"
    database_path: Path = BASE_DIR / "breastcare.db"
    session_hours: int = 12  # how long a sign-in lasts
    malignant_label: str = "M"  # the label that means malignant in the model


settings = Settings()
