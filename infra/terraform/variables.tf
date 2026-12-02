variable "aws_region" {
  type        = string
  default     = "ap-south-1"
  description = "AWS deployment region for Sulcus Clinical AI."
}

variable "imaging_vault_bucket" {
  type        = string
  default     = "sulcus-imaging-vault-145023097151"
  description = "Encrypted S3 bucket storing archived MRI/DICOM/NIfTI scans."
}

variable "frontend_bucket" {
  type        = string
  default     = "sulcus-frontend-origin-145023097151"
  description = "S3 origin bucket for CloudFront static frontend."
}
