
import json
import logging
import os
import threading
from datetime import datetime, timezone

import paho.mqtt.client as mqtt
from paho.mqtt.client import CallbackAPIVersion

from src.industrial_connectivity.ingestion import machine_store
from src.industrial_connectivity.schemas import MachineSensorData

logger = logging.getLogger(__name__)

MQTT_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "industrial/+/readings")
MQTT_CLIENT_ID = os.getenv("MQTT_CLIENT_ID", "industrial-ai-api")

_client = None
_client_lock = threading.Lock()


def _on_connect(client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        logger.error("MQTT connection failed: %s", reason_code)
        return

    logger.info("Connected to MQTT broker at %s:%s", MQTT_HOST, MQTT_PORT)
    client.subscribe(MQTT_TOPIC, qos=1)


def _on_message(client, userdata, message):
    try:
        payload = json.loads(message.payload.decode("utf-8"))

        payload.setdefault(
            "timestamp",
            datetime.now(timezone.utc).isoformat()
        )

        reading = MachineSensorData.model_validate(payload)
        machine_store.add_reading(reading)

        logger.info(
            "MQTT telemetry stored: machine=%s topic=%s",
            reading.machine_id,
            message.topic,
        )

    except Exception:
        logger.exception("Failed to process MQTT message on %s", message.topic)


def start_mqtt_subscriber():
    global _client

    with _client_lock:
        if _client is not None:
            return

        client = mqtt.Client(
            callback_api_version=CallbackAPIVersion.VERSION2,
            client_id=MQTT_CLIENT_ID,
            protocol=mqtt.MQTTv311,
        )

        client.on_connect = _on_connect
        client.on_message = _on_message
        client.reconnect_delay_set(min_delay=1, max_delay=30)

        client.connect_async(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_start()

        _client = client

    logger.info("MQTT subscriber startup requested.")


def stop_mqtt_subscriber():
    global _client

    with _client_lock:
        if _client is None:
            return

        client = _client
        _client = None

    client.disconnect()
    client.loop_stop()
    logger.info("MQTT subscriber stopped.")


def publish_reading(reading: MachineSensorData):
    client = mqtt.Client(
        callback_api_version=CallbackAPIVersion.VERSION2,
        client_id=f"{MQTT_CLIENT_ID}-publisher",
        protocol=mqtt.MQTTv311,
    )

    topic = f"industrial/{reading.machine_id}/readings"
    payload = json.dumps(reading.model_dump(mode="json"))

    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
        client.loop_start()

        result = client.publish(topic, payload, qos=1)
        result.wait_for_publish(timeout=10)

        if not result.is_published():
            raise TimeoutError("MQTT message was not published within 10 seconds.")

    finally:
        client.disconnect()
        client.loop_stop()

    return {
        "status": "published",
        "topic": topic,
        "machine_id": reading.machine_id,
    }
