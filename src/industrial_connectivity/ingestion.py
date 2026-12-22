
import os
from pathlib import Path
from threading import Lock
from datetime import datetime, timezone

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from src.industrial_connectivity.schemas import (
    MachineDataResponse,
    MachineSensorData,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS machine_readings (
    timestamp TIMESTAMPTZ NOT NULL,
    machine_id TEXT NOT NULL,
    machine_type TEXT NOT NULL,
    vibration_rms_g DOUBLE PRECISION NOT NULL,
    temperature_c DOUBLE PRECISION NOT NULL,
    pressure_bar DOUBLE PRECISION NOT NULL,
    motor_current_a DOUBLE PRECISION NOT NULL,
    rotational_speed_rpm DOUBLE PRECISION NOT NULL,
    operating_status TEXT NOT NULL
);
"""

CREATE_HYPERTABLE_SQL = """
SELECT create_hypertable(
    'machine_readings',
    'timestamp',
    if_not_exists => TRUE
);
"""

CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_machine_readings_machine_time
ON machine_readings (machine_id, timestamp DESC);
"""

SELECT_COLUMNS = """
timestamp, machine_id, machine_type,
vibration_rms_g, temperature_c, pressure_bar,
motor_current_a, rotational_speed_rpm, operating_status
"""


class MachineDataStore:
    """Persistent TimescaleDB-backed machine telemetry store."""

    def __init__(self):
        self._lock = Lock()
        self._initialized = False

    def _connect(self):
        if not DATABASE_URL:
            raise RuntimeError(
                "DATABASE_URL is missing. Check the project .env file."
            )

        return psycopg.connect(
            DATABASE_URL,
            connect_timeout=5,
            row_factory=dict_row,
        )

    def initialize(self):
        with self._lock:
            if self._initialized:
                return

            with self._connect() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(CREATE_TABLE_SQL)
                    cursor.execute(CREATE_HYPERTABLE_SQL)
                    cursor.execute(CREATE_INDEX_SQL)

            self._initialized = True
            print("TimescaleDB machine telemetry store initialized.")

    def add_reading(self, reading: MachineSensorData):
        if not self._initialized:
            self.initialize()

        payload = reading.model_dump()

        query = """
        INSERT INTO machine_readings (
            timestamp, machine_id, machine_type,
            vibration_rms_g, temperature_c, pressure_bar,
            motor_current_a, rotational_speed_rpm, operating_status
        )
        VALUES (
            %(timestamp)s, %(machine_id)s, %(machine_type)s,
            %(vibration_rms_g)s, %(temperature_c)s, %(pressure_bar)s,
            %(motor_current_a)s, %(rotational_speed_rpm)s,
            %(operating_status)s
        );
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, payload)

        return MachineDataResponse(
            status="success",
            message="Machine reading stored in TimescaleDB.",
            machine_id=reading.machine_id,
            received_at=datetime.now(timezone.utc),
        )

    def get_readings(self, machine_id: str, limit: int = 100):
        if not self._initialized:
            self.initialize()

        query = f"""
        SELECT {SELECT_COLUMNS}
        FROM machine_readings
        WHERE machine_id = %s
        ORDER BY timestamp DESC
        LIMIT %s;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (machine_id, limit))
                rows = cursor.fetchall()

        rows.reverse()
        return [MachineSensorData.model_validate(row) for row in rows]

    def get_machine_ids(self):
        if not self._initialized:
            self.initialize()

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT DISTINCT machine_id "
                    "FROM machine_readings ORDER BY machine_id;"
                )
                rows = cursor.fetchall()

        return [row["machine_id"] for row in rows]

    def get_latest_reading(self, machine_id: str):
        if not self._initialized:
            self.initialize()

        query = f"""
        SELECT {SELECT_COLUMNS}
        FROM machine_readings
        WHERE machine_id = %s
        ORDER BY timestamp DESC
        LIMIT 1;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (machine_id,))
                row = cursor.fetchone()

        return MachineSensorData.model_validate(row) if row else None

    def get_reading_count(self):
        if not self._initialized:
            self.initialize()

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) AS total FROM machine_readings;"
                )
                row = cursor.fetchone()

        return int(row["total"])


machine_store = MachineDataStore()
