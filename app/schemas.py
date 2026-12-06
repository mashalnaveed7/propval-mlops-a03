from pydantic import BaseModel, ConfigDict, Field


class PredictionInput(BaseModel):
    """Validate one California Housing property record."""

    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(gt=0, description="Median income")
    HouseAge: float = Field(ge=0, description="Median house age")
    AveRooms: float = Field(gt=0, description="Average rooms")
    AveBedrms: float = Field(gt=0, description="Average bedrooms")
    Population: float = Field(gt=0, description="Block population")
    AveOccup: float = Field(gt=0, description="Average occupancy")
    Latitude: float = Field(ge=32.0, le=42.5)
    Longitude: float = Field(ge=-125.0, le=-114.0)


class BatchPredictionInput(BaseModel):
    """Validate a batch containing multiple property records."""

    records: list[PredictionInput] = Field(min_length=1)


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
    latency_ms: float
    inference_source: str = "local"


class BatchPredictionResponse(BaseModel):
    predictions: list[float]
    count: int
    model_version: str
    latency_ms: float
    inference_source: str = "local"
