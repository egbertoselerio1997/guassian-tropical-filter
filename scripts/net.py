"""Corporate-proxy-safe HTTP session using the OS certificate store."""
import truststore

truststore.inject_into_ssl()

import requests  # noqa: E402

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "gtf-reproduction/0.1 (open-data download)"
