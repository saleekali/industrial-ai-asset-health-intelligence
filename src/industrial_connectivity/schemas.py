
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MachineSensorData(BaseModel):
    """Standardised sensor readings from an industrial machine."""

    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1)
    machine_type: str = Field(min_length=1)

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    vibration_rms_g: float = Field(ge=0)
    temperature_c: float
    pressure_bar: float = Field(ge=0)
    motor_current_a: float = Field(ge=0)
    rotational_speed_rpm: float = Field(ge=0)

    operating_status: Literal[
        "RUNNING",
        "IDLE",
        "STOPPED",
    ] = "RUNNING"


class MachineDataResponse(BaseModel):
    """Response returned after accepting machine sensor data."""

    status: str
    message: str
    machine_id: str
    received_at: datetime
