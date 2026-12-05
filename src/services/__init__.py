"""
Services package initialization.
Exports AzureService and get_cloud_service without shadowing the azure_service submodule.
"""
from src.services.azure_service import AzureService, get_cloud_service

__all__ = ["AzureService", "get_cloud_service"]
