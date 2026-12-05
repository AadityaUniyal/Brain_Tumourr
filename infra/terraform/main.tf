# Sulcus Clinical AI — Azure Infrastructure as Code (Terraform)
#
# Targets pre-provisioned resources in Resource Group `rg-sulcus-clinical-ai` (southeastasia).
# Before running `terraform plan` / `terraform apply` against the existing environment, import
# the pre-provisioned resources into Terraform state:
#
#   terraform import azurerm_storage_account.sulcus_storage /subscriptions/<SUB_ID>/resourceGroups/rg-sulcus-clinical-ai/providers/Microsoft.Storage/storageAccounts/stsulcusclinical5ecc
#   terraform import azurerm_storage_container.imaging_vault https://stsulcusclinical5ecc.blob.core.windows.net/imaging-vault
#   terraform import azurerm_storage_table.patient_records https://stsulcusclinical5ecc.table.core.windows.net/Tables('sulcuspatientrecords')
#   terraform import azurerm_storage_table.audit_events https://stsulcusclinical5ecc.table.core.windows.net/Tables('sulcusauditevents')
#   terraform import azurerm_container_app_environment.sulcus_env /subscriptions/<SUB_ID>/resourceGroups/rg-sulcus-clinical-ai/providers/Microsoft.App/managedEnvironments/cae-sulcus-clinical-ai

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}
}

# Pre-provisioned Resource Group
data "azurerm_resource_group" "sulcus" {
  name = var.resource_group_name
}

# 1. Encrypted Azure Storage Account (Blob Imaging Vault + Table Storage Clinical Registry)
resource "azurerm_storage_account" "sulcus_storage" {
  name                            = var.storage_account_name
  resource_group_name             = data.azurerm_resource_group.sulcus.name
  location                        = var.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  https_traffic_only_enabled      = true
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false

  tags = {
    project     = "sulcus-clinical-ai"
    environment = "production"
    compliance  = "hipaa-samd"
  }
}

# 2. Private Azure Blob Container (Raw MRI / DICOM / NIfTI & Tumor Board PDF Dossiers)
resource "azurerm_storage_container" "imaging_vault" {
  name                  = var.blob_container_name
  storage_account_id    = azurerm_storage_account.sulcus_storage.id
  container_access_type = "private"
}

# 3. Azure Table Storage: Longitudinal Patient Diagnostic Registry
resource "azurerm_storage_table" "patient_records" {
  name                 = var.patient_table_name
  storage_account_name = azurerm_storage_account.sulcus_storage.name
}

# 4. Azure Table Storage: HIPAA / FDA GMLP Clinical Audit Log
resource "azurerm_storage_table" "audit_events" {
  name                 = var.audit_table_name
  storage_account_name = azurerm_storage_account.sulcus_storage.name
}

# 5. Container images live in GitHub Container Registry (ghcr.io, public image, free).
#    The Azure Container Registry was deleted on 2026-12-05: Basic tier billed daily while empty.

# 6. Azure Container Apps Environment
resource "azurerm_container_app_environment" "sulcus_env" {
  name                = var.container_app_env_name
  location            = var.location
  resource_group_name = data.azurerm_resource_group.sulcus.name

  tags = {
    project = "sulcus-clinical-ai"
  }
}

# 7. Least-Privilege Managed Identity for Container App -> Azure Storage Access
resource "azurerm_user_assigned_identity" "sulcus_identity" {
  name                = "id-sulcus-clinical-ai"
  location            = var.location
  resource_group_name = data.azurerm_resource_group.sulcus.name
}

resource "azurerm_role_assignment" "storage_blob_contributor" {
  scope                = azurerm_storage_account.sulcus_storage.id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = azurerm_user_assigned_identity.sulcus_identity.principal_id
}

resource "azurerm_role_assignment" "storage_table_contributor" {
  scope                = azurerm_storage_account.sulcus_storage.id
  role_definition_name = "Storage Table Data Contributor"
  principal_id         = azurerm_user_assigned_identity.sulcus_identity.principal_id
}

# 8. Azure Container App (FastAPI backend + embedded frontend on port 8000)
resource "azurerm_container_app" "sulcus_app" {
  name                         = var.container_app_name
  container_app_environment_id = azurerm_container_app_environment.sulcus_env.id
  resource_group_name          = data.azurerm_resource_group.sulcus.name
  revision_mode                = "Single"

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.sulcus_identity.id]
  }

  # Values come from sensitive variables (set via TF_VAR_session_secret / TF_VAR_attending_access_code),
  # never from source control.
  secret {
    name  = "session-secret"
    value = var.session_secret
  }
  secret {
    name  = "attending-access-code"
    value = var.attending_access_code
  }

  ingress {
    external_enabled = true
    target_port      = 8000

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    # Scale to zero when idle so the app costs nothing without traffic. One replica at most: the
    # async job queue is in-process, so a second replica would not see the first one's jobs.
    min_replicas = 0
    max_replicas = 1

    container {
      name   = "sulcus-clinical-ai"
      image  = "${var.container_image}:${var.container_image_tag}"
      cpu    = 0.5
      memory = "1.0Gi"

      env {
        name  = "PORT"
        value = "8000"
      }
      env {
        name  = "AZURE_USE_MANAGED_IDENTITY"
        value = "1"
      }
      env {
        name  = "AZURE_CLIENT_ID"
        value = azurerm_user_assigned_identity.sulcus_identity.client_id
      }
      env {
        name  = "AZURE_STORAGE_ACCOUNT_NAME"
        value = azurerm_storage_account.sulcus_storage.name
      }
      env {
        name  = "AZURE_BLOB_CONTAINER"
        value = azurerm_storage_container.imaging_vault.name
      }
      env {
        name  = "AZURE_PATIENT_TABLE"
        value = azurerm_storage_table.patient_records.name
      }
      env {
        name  = "AZURE_AUDIT_TABLE"
        value = azurerm_storage_table.audit_events.name
      }
      env {
        name        = "SULCUS_SESSION_SECRET"
        secret_name = "session-secret"
      }
      env {
        name        = "SULCUS_ATTENDING_ACCESS_CODE"
        secret_name = "attending-access-code"
      }

      liveness_probe {
        transport               = "HTTP"
        path                    = "/health"
        port                    = 8000
        initial_delay           = 30
        interval_seconds        = 30
        timeout                 = 5
        failure_count_threshold = 3
      }

      readiness_probe {
        transport               = "HTTP"
        path                    = "/health"
        port                    = 8000
        interval_seconds        = 15
        timeout                 = 5
        failure_count_threshold = 3
      }
    }
  }

  depends_on = [
    azurerm_role_assignment.acr_pull,
    azurerm_role_assignment.storage_blob_contributor,
    azurerm_role_assignment.storage_table_contributor,
  ]
}
