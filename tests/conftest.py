"""Test-wide setup. Runs before any test module imports app or core.settings."""

import os

# Never export test runs to Langfuse, even when .env has keys. load_dotenv() does
# not override variables that are already set, so empty values win.
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
