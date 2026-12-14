import os

# The suite calls the inference routes far more often than a person would; the per-client limit is tested
# on its own in tests/test_security.py.
os.environ.setdefault("SULCUS_RATE_LIMIT_PER_MIN", "100000")
