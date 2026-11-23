"""Hypothesis profiles: a quick default for `make test`, the full gate for `make test-gate`."""

import os

from hypothesis import settings

settings.register_profile("default", max_examples=300, deadline=None, derandomize=True, database=None)
settings.register_profile("gate", max_examples=10000, deadline=None, derandomize=True, database=None)
settings.load_profile(os.environ.get("APEX_HYPOTHESIS_PROFILE", "default"))
