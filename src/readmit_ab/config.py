"""Shared configuration for every service and offline job of the experiment.

One ``Settings`` object is the single source of truth for the constants that must be identical
across processes (hash salt, capacity share, simulated efficacy, pre-registered design). Reading
them from environment variables keeps the Docker image identical for the router, the two variant
services, the simulator, the analyzer and the offline studies: only the environment differs.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Experiment arms. "a" is the champion (control), "b" the challenger (treatment).
VARIANTS: tuple[str, str] = ("a", "b")

#: MLflow registry alias served by each arm. Aliases (not version numbers) are the deployment
#: contract, so promoting a new model never requires a code or config change in the services.
ALIAS_BY_VARIANT: dict[str, str] = {"a": "champion", "b": "challenger"}

#: ``discharge_disposition_id`` codes meaning "expired" or "hospice". These patients cannot be
#: readmitted, so keeping them would bias the base rate downwards and reward a model for
#: predicting death (Strack et al., 2014).
DEAD_OR_HOSPICE: tuple[int, ...] = (11, 13, 14, 19, 20, 21)


class Settings(BaseSettings):
    """Environment-driven settings (no prefix, case-insensitive variable names)."""

    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    # --- reproducibility and storage -------------------------------------------------------
    seed: int = Field(42, description="Global seed (split, models, bootstrap).")
    data_dir: str = Field("/data", description="Contains raw/ and processed/.")
    state_dir: str = Field("/state", description="Exposure database and run manifests.")
    reports_dir: str = Field("/reports", description="Figures and result files.")

    # --- model registry --------------------------------------------------------------------
    mlflow_tracking_uri: str = "http://mlflow:5000"
    model_name: str = Field("readmission", description="Single registered model; v1 = A, v2 = B.")
    model_alias: str = Field("champion", description="Alias loaded by a variant service.")
    variant_name: Literal["a", "b"] = Field("a", description="Label of a variant service.")

    # --- experiment design -----------------------------------------------------------------
    experiment_id: str = "readmit-ab-2026-12"
    experiment_salt: str = Field("readmit-ab-2026-12:salt-v1", description="Hash salt of the assignment.")
    treatment_share: float = Field(0.5, ge=0.0, le=1.0, description="Traffic share of B (fixed mode).")
    n_buckets: int = Field(10000, gt=0)
    allocation_mode: Literal["fixed", "thompson"] = "fixed"
    thompson_min_share: float = Field(0.05, ge=0.0, le=0.5, description="Allocation floor per arm.")

    # --- serving ---------------------------------------------------------------------------
    variant_a_url: str = "http://variant-a:8000"
    variant_b_url: str = "http://variant-b:8000"
    shadow_scoring: bool = Field(True, description="Score every patient with both models.")
    exposure_db: str = "/state/exposure.db"
    extra_latency_ms: float = Field(0.0, ge=0.0, description="Fault injection on a variant.")
    reload_interval_s: int = Field(30, gt=0, description="Registry alias polling period.")

    # --- decision problem and simulated outcome --------------------------------------------
    capacity_share: float = Field(
        0.15, gt=0.0, lt=1.0, description="Share of patients the call centre can phone."
    )
    p_avoid: float = Field(0.30, ge=0.0, le=1.0, description="Efficacy of the call in the simulated outcome.")
    outcome_seed: int = Field(20261207, description="Seed of the latent responder draw.")

    # --- pre-registered statistical design -------------------------------------------------
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    power: float = Field(0.90, gt=0.0, lt=1.0)
    mde_abs: float = Field(0.003, gt=0.0, description="Minimum detectable effect (absolute).")
    planned_n_per_arm: int = Field(180000, gt=0)
    planned_days: int = Field(28, gt=0)
    n_looks: int = Field(4, gt=0, description="Pre-registered interim looks.")

    # --- analyzer --------------------------------------------------------------------------
    analyzer_interval_s: int = Field(5, gt=0)
    analyzer_port: int = Field(9105, gt=0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings.

    Cached so that every module sees the same object; tests that change the environment call
    ``get_settings.cache_clear()`` or build ``Settings(...)`` directly.
    """
    return Settings()
