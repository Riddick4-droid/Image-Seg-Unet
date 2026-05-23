"""
Pydantic schemas for the U‑Net segmentation API.
Defines the expected response shape and optional settings.
"""

from pydantic import BaseModel, Field #optionally use TypedDict if for schema design

class PredictionResponse(BaseModel):
    """
    Response returned after running inference on an uploaded image.
    This guides the way we want the respinse from the model to be.
    """
    mask = list[list[int]] = Field(
        ..., description="2D Binary mask as a list of rows (0,1)"
    )
    mask_base64: str =Field(
        ..., description="binary mask encoded as  a base64 PNG string"
    )
    overlay_base64: str = Field(
        ..., description="overlay image (red mask on original) encoded as base64 PNG"
    )
    iou_estimate : float = Field(
        0.0, description="placeholder IoU (only available if ground truth provided)"
    )

    class config:
        json_schema_extra = {
            "example":{
                "mask":[[0,0,1],[0,1,1],[1,1,0]],
                "mask_base64": "iVBORw0KGgo...",
                "overlay_base64": "iVBORw0KGgo...",
                "iou_estimate": 0.0
            }
        }

class HealthResponse(BaseModel):
    status: str ="healthy"
    model_loaded = bool
