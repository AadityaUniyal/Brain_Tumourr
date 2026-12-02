output "imaging_vault_bucket" {
  value = aws_s3_bucket.imaging_vault.bucket
}

output "patient_records_table_arn" {
  value = aws_dynamodb_table.patient_records.arn
}

output "audit_events_table_arn" {
  value = aws_dynamodb_table.audit_events.arn
}

output "backend_iam_role_arn" {
  value = aws_iam_role.sulcus_backend_role.arn
}
