"""Request and response models. FastAPI uses these to validate input and to
generate the interactive documentation at /docs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from .config import FEATURES

_feature_fields = {
    "Time": (float, Field(ge=0, allow_inf_nan=False, description="Seconds since the first transaction in the dataset")),
    "Amount": (float, Field(ge=0, allow_inf_nan=False, description="Transaction amount")),
}
for _name in FEATURES:
    _feature_fields.setdefault(
        _name, (float, Field(allow_inf_nan=False, description="Anonymised PCA component of the original features"))
    )

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    **_feature_fields,
)


class Reason(BaseModel):
    feature: str
    value: float = Field(description="The value sent in the request")
    contribution: float = Field(description="SHAP value: change in fraud probability caused by this feature")
    direction: Literal["towards_fraud", "towards_legitimate"]


class Explanation(BaseModel):
    base_probability: float = Field(description="Average fraud probability before looking at this transaction")
    top_reasons: list[Reason]
    summary: str


class Prediction(BaseModel):
    fraud_probability: float
    decision: Literal["flag_for_review", "approve"]
    threshold: float
    explanation: Explanation | None = None
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=100)  # type: ignore[valid-type]


class BatchResponse(BaseModel):
    predictions: list[Prediction]
