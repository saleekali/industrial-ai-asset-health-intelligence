
import logging
import os
from pathlib import Path
from typing import Optional

from asyncua import Client
from dotenv import load_dotenv

from src.industrial_connectivity.schemas import MachineSensorData

logger = logging.getLogger(__name__)

# Load environment variables from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

OPCUA_ENDPOINT = os.getenv("OPCUA_ENDPOINT")

DEFAULT_NODE_MAP = {
    "vibration_rms_g": "ns=2;s=Machine.VibrationRMS",
    "temperature_c": "ns=2;s=Machine.Temperature",
    "pressure_bar": "ns=2;s=Machine.Pressure",
    "motor_current_a": "ns=2;s=Machine.MotorCurrent",
    "rotational_speed_rpm": "ns=2;s=Machine.RotationalSpeed",
    "operating_status": "ns=2;s=Machine.OperatingStatus",
}


def _normalise_status(value):
    status = str(value).strip().upper()

    if status not in {"RUNNING", "IDLE", "STOPPED"}:
        raise ValueError(
            f"Unsupported machine operating status: {value}"
        )

    return status


async def read_machine_from_opcua(
    endpoint: Optional[str] = None,
    machine_id: str = "OPCUA-MOTOR-001",
    machine_type: str = "industrial_motor",
    node_map: Optional[dict] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
):
    endpoint = endpoint or OPCUA_ENDPOINT or os.getenv("OPCUA_ENDPOINT")

    if not endpoint:
        raise ValueError(
            "OPCUA_ENDPOINT is missing. Configure it in the project .env file."
        )

    nodes = node_map or DEFAULT_NODE_MAP

    client = Client(url=endpoint)

    if username:
        client.set_user(username)

    if password:
        client.set_password(password)

    async with client:
        values = {}

        for field, node_id in nodes.items():
            node = client.get_node(node_id)
            values[field] = await node.read_value()

    values["operating_status"] = _normalise_status(
        values["operating_status"]
    )

    return MachineSensorData(
        machine_id=machine_id,
        machine_type=machine_type,
        **values,
    )


async def ingest_opcua_reading(**kwargs):
    from src.industrial_connectivity.ingestion import machine_store

    reading = await read_machine_from_opcua(**kwargs)

    return machine_store.add_reading(reading)
