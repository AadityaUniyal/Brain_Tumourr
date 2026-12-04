"""
Azure Cloud Integration Service for Sulcus Clinical AI:
- Azure Blob Storage (Encrypted Imaging Vault for MRI/DICOM/NIfTI Artifacts)
- Azure Table Storage (O(limit) reverse-timestamp Patient Registry & Clinical Audit Log)
"""
import datetime
import json
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sulcus.azure")

AZURE_CONN_STR = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "")
AZURE_BLOB_CONTAINER = os.environ.get("AZURE_BLOB_CONTAINER", "imaging-vault")
AZURE_PATIENT_TABLE = os.environ.get("AZURE_PATIENT_TABLE", "sulcuspatientrecords")
AZURE_AUDIT_TABLE = os.environ.get("AZURE_AUDIT_TABLE", "sulcusauditevents")


def _rev_ts_key() -> str:
    """Generates a lexicographically descending reverse-epoch RowKey for O(limit) recent queries."""
    rev = 9999999999999 - int(time.time() * 1000)
    return f"{rev:013d}_{uuid.uuid4().hex[:6]}"


def _serialize_entity(data: Dict[str, Any]) -> Dict[str, Any]:
    """Serializes nested dicts/lists to JSON strings for Azure Table Storage compatibility."""
    out: Dict[str, Any] = {}
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, (dict, list)):
            out[k] = json.dumps(v)
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _deserialize_entity(entity: Dict[str, Any]) -> Dict[str, Any]:
    """Restores JSON-encoded nested fields and strips internal Azure Table keys."""
    out: Dict[str, Any] = {}
    for k, v in entity.items():
        if k in ("PartitionKey", "RowKey", "etag", "Timestamp"):
            continue
        if isinstance(v, str) and (v.startswith("{") or v.startswith("[")):
            try:
                out[k] = json.loads(v)
                continue
            except Exception:
                pass
        out[k] = v
    return out


class AzureService:
    def __init__(self, conn_str: Optional[str] = None):
        self.conn_str = conn_str or os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "")
        self.enabled = False
        self.blob_service = None
        self.patient_table = None
        self.audit_table = None
        if self.conn_str:
            self._init_clients()

    def _init_clients(self):
        try:
            from azure.storage.blob import BlobServiceClient
            from azure.data.tables import TableServiceClient

            self.blob_service = BlobServiceClient.from_connection_string(self.conn_str)
            self.table_service = TableServiceClient.from_connection_string(self.conn_str)
            self.patient_table = self.table_service.get_table_client(AZURE_PATIENT_TABLE)
            self.audit_table = self.table_service.get_table_client(AZURE_AUDIT_TABLE)
            self.enabled = True
            logger.info("AzureService initialized (Blob container=%s)", AZURE_BLOB_CONTAINER)
        except Exception as e:
            logger.warning("AzureService initialization failed: %s", str(e))
            self.enabled = False

    def save_patient_record(self, patient_id: str, record_data: Dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        try:
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            entity = {
                "PartitionKey": "CASE",
                "RowKey": _rev_ts_key(),
                "patient_id": str(patient_id),
                "timestamp": now_iso,
                "recorded_at": now_iso,
                **_serialize_entity(record_data),
            }
            self.patient_table.upsert_entity(entity)
            return True
        except Exception as e:
            logger.error("Azure save_patient_record failed: %s", str(e))
            return False

    def archive_imaging_artifact(
        self,
        patient_id: str,
        filename: str,
        file_bytes: bytes,
        content_type: str = "application/octet-stream",
        artifact_type: str = "raw_scan",
    ) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            from azure.storage.blob import ContentSettings

            blob_name = f"vault/{patient_id}/{artifact_type}_{filename}"
            blob_client = self.blob_service.get_blob_client(container=AZURE_BLOB_CONTAINER, blob=blob_name)
            blob_client.upload_blob(
                file_bytes,
                overwrite=True,
                content_settings=ContentSettings(content_type=content_type),
            )
            return f"azure://{AZURE_BLOB_CONTAINER}/{blob_name}"
        except Exception as e:
            logger.error("Azure archive_imaging_artifact failed: %s", str(e))
            return None

    def get_imaging_artifact_bytes(self, uri: str) -> Optional[Tuple[bytes, str]]:
        if not self.enabled or not uri:
            return None
        prefix = f"azure://{AZURE_BLOB_CONTAINER}/"
        if not str(uri).startswith(prefix):
            return None
        try:
            blob_name = str(uri).replace(prefix, "", 1)
            blob_client = self.blob_service.get_blob_client(container=AZURE_BLOB_CONTAINER, blob=blob_name)
            props = blob_client.get_blob_properties()
            data = blob_client.download_blob().readall()
            ct = (props.content_settings.content_type if props.content_settings else None) or "application/octet-stream"
            return data, ct
        except Exception as e:
            logger.error("Azure get_imaging_artifact_bytes failed: %s", str(e))
            return None

    def log_audit_event(self, event_type: str, actor_id: str, details: Dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        try:
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            entity = {
                "PartitionKey": "AUDIT",
                "RowKey": _rev_ts_key(),
                "event_id": f"EVT-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d%H%M%S%f')}",
                "timestamp": now_iso,
                "event_type": event_type,
                "actor_id": actor_id,
                "details": json.dumps(details),
            }
            self.audit_table.upsert_entity(entity)
            return True
        except Exception as e:
            logger.error("Azure log_audit_event failed: %s", str(e))
            return False

    def get_recent_patient_records(self, patient_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            safe_pid = str(patient_id).replace("'", "''")
            entities = self.patient_table.query_entities(
                query_filter=f"PartitionKey eq 'CASE' and patient_id eq '{safe_pid}'"
            )
            out = [_deserialize_entity(e) for e in entities]
            return out[:limit]
        except Exception as e:
            logger.error("Azure get_recent_patient_records failed: %s", str(e))
            return []

    def list_recent_patient_records(self, limit: int = 25) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            bounded = max(1, min(int(limit), 100))
            entities = self.patient_table.query_entities(
                query_filter="PartitionKey eq 'CASE'",
                results_per_page=bounded,
            )
            out = []
            for e in entities:
                out.append(_deserialize_entity(e))
                if len(out) >= bounded:
                    break
            return out
        except Exception as e:
            logger.error("Azure list_recent_patient_records failed: %s", str(e))
            return []

    def list_recent_audit_events(self, limit: int = 25) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            bounded = max(1, min(int(limit), 100))
            entities = self.audit_table.query_entities(
                query_filter="PartitionKey eq 'AUDIT'",
                results_per_page=bounded,
            )
            out = []
            for e in entities:
                out.append(_deserialize_entity(e))
                if len(out) >= bounded:
                    break
            return out
        except Exception as e:
            logger.error("Azure list_recent_audit_events failed: %s", str(e))
            return []

    def save_case_note(self, patient_id: str, note: str, actor_id: str = "attending_physician") -> bool:
        if not self.enabled:
            return False
        try:
            safe_pid = str(patient_id).replace("'", "''")
            entities = list(
                self.patient_table.query_entities(
                    query_filter=f"PartitionKey eq 'CASE' and patient_id eq '{safe_pid}'"
                )
            )
            if entities:
                ent = entities[0]
                ent["attending_notes"] = str(note)[:2000]
                ent["notes_updated_by"] = str(actor_id)
                self.patient_table.upsert_entity(ent)
            else:
                self.save_patient_record(
                    patient_id=patient_id,
                    record_data={"attending_notes": str(note)[:2000], "notes_updated_by": str(actor_id)},
                )
            return True
        except Exception as e:
            logger.error("Azure save_case_note failed: %s", str(e))
            return False

    def delete_patient_record(self, patient_id: str) -> int:
        if not self.enabled:
            return 0
        try:
            safe_pid = str(patient_id).replace("'", "''")
            entities = list(
                self.patient_table.query_entities(
                    query_filter=f"PartitionKey eq 'CASE' and patient_id eq '{safe_pid}'"
                )
            )
            deleted = 0
            for ent in entities:
                self.patient_table.delete_entity(partition_key=ent["PartitionKey"], row_key=ent["RowKey"])
                deleted += 1
            return deleted
        except Exception as e:
            logger.error("Azure delete_patient_record failed: %s", str(e))
            return 0


azure_service = AzureService()
