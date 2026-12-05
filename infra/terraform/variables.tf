variable "location" {
  type        = string
  default     = "southeastasia"
  description = "Azure deployment region for Sulcus Clinical AI."
}

variable "resource_group_name" {
  type        = string
  default     = "rg-sulcus-clinical-ai"
  description = "Existing Azure Resource Group hosting Sulcus Clinical AI infrastructure."
}

variable "storage_account_name" {
  type        = string
  default     = "stsulcusclinical5ecc"
  description = "Azure Storage Account backing Blob imaging vault and Table Storage registries."
}

variable "blob_container_name" {
  type        = string
  default     = "imaging-vault"
  description = "Private Azure Blob container storing archived MRI/DICOM/NIfTI scans and dossiers."
}

variable "patient_table_name" {
  type        = string
  default     = "sulcuspatientrecords"
  description = "Azure Table Storage table storing longitudinal patient diagnostic records."
}

variable "audit_table_name" {
  type        = string
  default     = "sulcusauditevents"
  description = "Azure Table Storage table storing HIPAA/FDA GMLP audit events."
}

variable "container_app_env_name" {
  type        = string
  default     = "cae-sulcus-clinical-ai"
  description = "Azure Container Apps Environment hosting the clinical API and frontend."
}

variable "container_app_name" {
  type        = string
  default     = "ca-sulcus-clinical-ai"
  description = "Azure Container App name for Sulcus Clinical AI."
}

variable "container_image" {
  type        = string
  default     = "ghcr.io/aadityauniyal/sulcus-clinical-ai"
  description = "Public container image (without tag) in GitHub Container Registry."
}

variable "container_image_tag" {
  type        = string
  default     = "latest"
  description = "Container image tag deployed to Azure Container Apps."
}

variable "session_secret" {
  type        = string
  sensitive   = true
  description = "Key used to sign session tokens (long random string). Set with TF_VAR_session_secret."
}

variable "attending_access_code" {
  type        = string
  sensitive   = true
  description = "Access code for the attending role. Set with TF_VAR_attending_access_code."
}
