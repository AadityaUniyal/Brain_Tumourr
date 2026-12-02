terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# 1. Encrypted S3 Imaging Vault (Raw MRI / DICOM / NIfTI Artifacts)
resource "aws_s3_bucket" "imaging_vault" {
  bucket = var.imaging_vault_bucket
}

resource "aws_s3_bucket_server_side_encryption_configuration" "imaging_vault_sse" {
  bucket = aws_s3_bucket.imaging_vault.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "imaging_vault_pab" {
  bucket                  = aws_s3_bucket.imaging_vault.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# 2. S3 Frontend Origin Bucket
resource "aws_s3_bucket" "frontend_origin" {
  bucket = var.frontend_bucket
}

resource "aws_s3_bucket_public_access_block" "frontend_pab" {
  bucket                  = aws_s3_bucket.frontend_origin.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# 3. DynamoDB Patient Registry (with GSI1 O(limit) recent query index)
resource "aws_dynamodb_table" "patient_records" {
  name         = "sulcus_patient_records"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "patient_id"
  range_key    = "timestamp"

  attribute {
    name = "patient_id"
    type = "S"
  }
  attribute {
    name = "timestamp"
    type = "S"
  }
  attribute {
    name = "gsi1_pk"
    type = "S"
  }
  attribute {
    name = "gsi1_sk"
    type = "S"
  }

  global_secondary_index {
    name            = "GSI1"
    hash_key        = "gsi1_pk"
    range_key       = "gsi1_sk"
    projection_type = "ALL"
  }

  point_in_time_recovery {
    enabled = true
  }
}

# 4. DynamoDB Clinical Audit Log (with GSI1 O(limit) recent query index)
resource "aws_dynamodb_table" "audit_events" {
  name         = "sulcus_audit_events"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "event_id"
  range_key    = "timestamp"

  attribute {
    name = "event_id"
    type = "S"
  }
  attribute {
    name = "timestamp"
    type = "S"
  }
  attribute {
    name = "gsi1_pk"
    type = "S"
  }
  attribute {
    name = "gsi1_sk"
    type = "S"
  }

  global_secondary_index {
    name            = "GSI1"
    hash_key        = "gsi1_pk"
    range_key       = "gsi1_sk"
    projection_type = "ALL"
  }
}

# 5. Least-Privilege IAM Role for Sulcus Compute Node
resource "aws_iam_role" "sulcus_backend_role" {
  name = "sulcus-clinical-ai-ec2-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "sulcus_backend_policy" {
  name = "sulcus-least-privilege-data-access"
  role = aws_iam_role.sulcus_backend_role.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.imaging_vault.arn, "${aws_s3_bucket.imaging_vault.arn}/*"]
      },
      {
        Effect = "Allow"
        Action = [
          "dynamodb:PutItem",
          "dynamodb:GetItem",
          "dynamodb:UpdateItem",
          "dynamodb:DeleteItem",
          "dynamodb:Query",
          "dynamodb:Scan"
        ]
        Resource = [
          aws_dynamodb_table.patient_records.arn,
          "${aws_dynamodb_table.patient_records.arn}/index/*",
          aws_dynamodb_table.audit_events.arn,
          "${aws_dynamodb_table.audit_events.arn}/index/*"
        ]
      }
    ]
  })
}
