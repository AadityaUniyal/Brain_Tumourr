"""
Locust load test suite for Sulcus Clinical AI endpoints.
Run headless against local server (or replace --host with your Azure Container Apps FQDN):
    python -m locust -f tests/locustfile.py --headless -u 10 -r 2 -t 15s \
        --host http://localhost:8000 --csv benchmarks/locust
"""
from locust import HttpUser, between, task


class SulcusClinicianUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task(1)
    def check_health(self):
        self.client.get("/health", name="GET /health")

    @task(3)
    def list_registry(self):
        self.client.get("/api/v1/registry?limit=15", name="GET /api/v1/registry")

    @task(2)
    def list_audit_events(self):
        self.client.get("/api/v1/audit-events?limit=15", name="GET /api/v1/audit-events")

    @task(2)
    def evaluate_rano_serial(self):
        self.client.post(
            "/api/v1/rano-serial",
            json={
                "baseline_major_mm": 32.0,
                "baseline_minor_mm": 22.0,
                "baseline_volume_cm3": 3.17,
                "followup_major_mm": 38.5,
                "followup_minor_mm": 26.0,
                "followup_volume_cm3": 4.80,
                "interval_weeks": 10,
                "post_radiation": True,
                "idh_mutant": False,
            },
            name="POST /api/v1/rano-serial",
        )
