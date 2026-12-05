output "storage_account_id" {
  value       = azurerm_storage_account.sulcus_storage.id
  description = "Resource ID of the Azure Storage Account."
}

output "imaging_vault_container_name" {
  value       = azurerm_storage_container.imaging_vault.name
  description = "Name of the private Azure Blob container storing archived imaging artifacts."
}

output "patient_records_table_name" {
  value       = azurerm_storage_table.patient_records.name
  description = "Azure Table Storage table name for longitudinal patient records."
}

output "audit_events_table_name" {
  value       = azurerm_storage_table.audit_events.name
  description = "Azure Table Storage table name for HIPAA/FDA GMLP audit events."
}

output "container_app_environment_id" {
  value       = azurerm_container_app_environment.sulcus_env.id
  description = "Resource ID of the Azure Container Apps Environment."
}

output "container_app_fqdn" {
  value       = azurerm_container_app.sulcus_app.ingress[0].fqdn
  description = "Public HTTPS FQDN of the Azure Container App."
}
