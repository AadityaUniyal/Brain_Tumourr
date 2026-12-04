"""
AWS Cloud Persistence and Storage Service for Sulcus Clinical AI.
Manages Amazon DynamoDB persistence for patient diagnostic telemetry,
S3 medical imaging archiving, and FDA/HIPAA audit event logging.
"""
import os
import json
import logging
import datetime
from decimal import Decimal
from typing import Dict, Any, Optional, Tuple

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

logger = logging.getLogger("sulcus.aws_service")

# AWS Resource Configuration
AWS_REGION = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "ap-south-1"))
DYNAMO_PATIENT_TABLE = os.environ.get("DYNAMO_PATIENT_TABLE", "sulcus_patient_records")
DYNAMO_AUDIT_TABLE = os.environ.get("DYNAMO_AUDIT_TABLE", "sulcus_audit_events")
S3_IMAGING_VAULT = os.environ.get("S3_IMAGING_VAULT", "sulcus-imaging-vault-145023097151")


def _convert_floats_to_decimals(obj: Any) -> Any:
    """Recursively converts Python float objects to Decimal for DynamoDB serialization."""
    if isinstance(obj, float):
        return Decimal(str(round(obj, 6)))
    elif isinstance(obj, dict):
        return {k: _convert_floats_to_decimals(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_floats_to_decimals(v) for v in obj]
    return obj


def _clean_dynamo_value(val: Any) -> Any:
    """Recursively converts DynamoDB Decimal objects back to Python float/int for JSON serialization."""
    if isinstance(val, Decimal):
        return float(val) if val % 1 else int(val)
    elif isinstance(val, dict):
        return {k: _clean_dynamo_value(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [_clean_dynamo_value(v) for v in val]
    return val


class AWSService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AWSService, cls).__new__(cls)
            cls._instance._init_clients()
        return cls._instance

    def _init_clients(self):
        try:
            self.session = boto3.Session(region_name=AWS_REGION)
            self.dynamodb = self.session.resource("dynamodb", region_name=AWS_REGION)
            self.s3_client = self.session.client("s3", region_name=AWS_REGION)
            self.patient_table = self.dynamodb.Table(DYNAMO_PATIENT_TABLE)
            self.audit_table = self.dynamodb.Table(DYNAMO_AUDIT_TABLE)
            self.enabled = True
            logger.info("AWSService initialized successfully for region %s", AWS_REGION)
        except Exception as e:
            logger.warning("AWSService initialization disabled: %s", str(e))
            self.enabled = False

    def save_patient_record(self, patient_id: str, record_data: Dict[str, Any]) -> bool:
        """Persists clinical inference telemetry to DynamoDB table."""
        if not self.enabled:
            return False
        try:
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            item = {
                "patient_id": str(patient_id),
                "timestamp": now_iso,
                "recorded_at": now_iso,
                "gsi1_pk": "CASE",
                "gsi1_sk": now_iso,
                **_convert_floats_to_decimals(record_data),
            }
            self.patient_table.put_item(Item=item)
            logger.info("Persisted diagnostic record for patient %s to DynamoDB", patient_id)
            return True
        except (ClientError, NoCredentialsError) as e:
            logger.error("Failed to write to DynamoDB %s: %s", DYNAMO_PATIENT_TABLE, str(e))
            return False
        except Exception as e:
            logger.error("Unexpected error saving patient record: %s", str(e))
            return False

    def archive_imaging_artifact(
        self,
        patient_id: str,
        filename: str,
        file_bytes: bytes,
        content_type: str = "application/octet-stream",
        artifact_type: str = "raw_scan",
    ) -> Optional[str]:
        """Archives raw scan or visual plate to S3 imaging vault."""
        if not self.enabled:
            return None
        try:
            key = f"vault/{patient_id}/{artifact_type}_{filename}"
            self.s3_client.put_object(
                Bucket=S3_IMAGING_VAULT,
                Key=key,
                Body=file_bytes,
                ContentType=content_type,
                Metadata={
                    "patient-id": str(patient_id),
                    "artifact-type": artifact_type,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
            )
            s3_uri = f"s3://{S3_IMAGING_VAULT}/{key}"
            logger.info("Archived %s artifact to %s", artifact_type, s3_uri)
            return s3_uri
        except Exception as e:
            logger.error("Failed to archive artifact to S3: %s", str(e))
            return None

    def log_audit_event(
        self,
        event_type: str,
        actor_id: str,
        details: Dict[str, Any],
    ) -> bool:
        """Logs HIPAA/FDA compliant audit event to DynamoDB."""
        if not self.enabled:
            return False
        try:
            event_id = f"EVT-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            item = {
                "event_id": event_id,
                "timestamp": now_iso,
                "gsi1_pk": "AUDIT",
                "gsi1_sk": now_iso,
                "event_type": event_type,
                "actor_id": actor_id,
                "details": _convert_floats_to_decimals(details),
            }
            self.audit_table.put_item(Item=item)
            return True
        except Exception as e:
            logger.error("Failed to log audit event: %s", str(e))
            return False

    def get_recent_patient_records(self, patient_id: str, limit: int = 10) -> list:
        """Retrieves historical diagnostic records for a patient from DynamoDB."""
        if not self.enabled:
            return []
        try:
            from boto3.dynamodb.conditions import Key
            response = self.patient_table.query(
                KeyConditionExpression=Key("patient_id").eq(str(patient_id)),
                ScanIndexForward=False,
                Limit=limit,
            )
            items = response.get("Items", [])
            return [_clean_dynamo_value(item) for item in items]
        except Exception as e:
            logger.error("Failed to query patient records: %s", str(e))
            return []

    def _scan_sorted_recent(self, table, limit: int = 25, max_pages: int = 6) -> list:
        """Paginates a bounded scan across DynamoDB and sorts all scanned items by timestamp descending."""
        bounded_limit = max(1, min(int(limit), 100))
        items = []
        scan_kwargs = {"Limit": 100}
        for _ in range(max_pages):
            response = table.scan(**scan_kwargs)
            items.extend(_clean_dynamo_value(item) for item in response.get("Items", []))
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            scan_kwargs["ExclusiveStartKey"] = last_key
        items.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return items[:bounded_limit]

    def _query_gsi_recent(self, table, pk_value: str, limit: int = 25) -> Optional[list]:
        """O(limit) constant-time recent query using Global Secondary Index GSI1."""
        bounded_limit = max(1, min(int(limit), 100))
        try:
            from boto3.dynamodb.conditions import Key
            response = table.query(
                IndexName="GSI1",
                KeyConditionExpression=Key("gsi1_pk").eq(pk_value),
                ScanIndexForward=False,
                Limit=bounded_limit,
            )
            items = [_clean_dynamo_value(item) for item in response.get("Items", [])]
            return items if items else None
        except Exception as e:
            logger.debug("GSI1 query unavailable for %s (%s), falling back to scan", pk_value, str(e))
            return None

    def list_recent_patient_records(self, limit: int = 25) -> list:
        """Lists recent cohort diagnostic records ordered by timestamp descending (GSI1 O(limit) fast path)."""
        if not self.enabled:
            return []
        try:
            gsi_items = self._query_gsi_recent(self.patient_table, "CASE", limit=limit)
            if gsi_items is not None:
                return gsi_items
            return self._scan_sorted_recent(self.patient_table, limit=limit)
        except Exception as e:
            logger.error("Failed to list recent patient records: %s", str(e))
            return []

    def list_recent_audit_events(self, limit: int = 25) -> list:
        """Lists recent HIPAA/FDA audit events ordered by timestamp descending (GSI1 O(limit) fast path)."""
        if not self.enabled:
            return []
        try:
            gsi_items = self._query_gsi_recent(self.audit_table, "AUDIT", limit=limit)
            if gsi_items is not None:
                return gsi_items
            return self._scan_sorted_recent(self.audit_table, limit=limit)
        except Exception as e:
            logger.error("Failed to list audit events: %s", str(e))
            return []

    def get_imaging_artifact_bytes(self, s3_uri: str) -> Optional[Tuple[bytes, str]]:
        """Safely retrieves archived scan bytes and content-type from S3 vault."""
        if not self.enabled or not s3_uri:
            return None
        expected_prefix = f"s3://{S3_IMAGING_VAULT}/vault/"
        if not str(s3_uri).startswith(expected_prefix):
            return None
        try:
            key = str(s3_uri).replace(f"s3://{S3_IMAGING_VAULT}/", "", 1)
            obj = self.s3_client.get_object(Bucket=S3_IMAGING_VAULT, Key=key)
            return obj["Body"].read(), obj.get("ContentType", "application/octet-stream")
        except Exception as e:
            logger.error("Failed to fetch artifact from S3 (%s): %s", s3_uri, str(e))
            return None

    def save_case_note(self, patient_id: str, note: str, actor_id: str = "attending_physician") -> bool:
        """Updates the latest patient record with attending clinical impressions."""
        if not self.enabled:
            return False
        try:
            records = self.get_recent_patient_records(patient_id=patient_id, limit=1)
            if records and "timestamp" in records[0]:
                self.patient_table.update_item(
                    Key={"patient_id": str(patient_id), "timestamp": records[0]["timestamp"]},
                    UpdateExpression="SET attending_notes = :n, notes_updated_by = :a",
                    ExpressionAttributeValues={":n": str(note)[:2000], ":a": str(actor_id)},
                )
            else:
                self.save_patient_record(
                    patient_id=patient_id,
                    record_data={"attending_notes": str(note)[:2000], "notes_updated_by": str(actor_id)},
                )
            return True
        except Exception as e:
            logger.error("Failed to save case note for %s: %s", patient_id, str(e))
            return False

    def delete_patient_record(self, patient_id: str) -> int:
        """Deletes all diagnostic records for a patient_id from DynamoDB (for test/case cleanup)."""
        if not self.enabled:
            return 0
        try:
            records = self.get_recent_patient_records(patient_id=patient_id, limit=50)
            deleted = 0
            for rec in records:
                if "timestamp" in rec:
                    self.patient_table.delete_item(
                        Key={"patient_id": str(patient_id), "timestamp": rec["timestamp"]}
                    )
                    deleted += 1
            return deleted
        except Exception as e:
            logger.error("Failed to delete patient records for %s: %s", patient_id, str(e))
            return 0


# Module singleton instance (routes to Azure Blob + Table Storage when configured)
if os.environ.get("AZURE_STORAGE_CONNECTION_STRING") or os.environ.get("CLOUD_PROVIDER", "").lower() == "azure":
    from src.services.azure_service import azure_service as aws_service
else:
    aws_service = AWSService()
