"""Use bundled LiteLLM pricing data during offline test collection."""

import os

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
