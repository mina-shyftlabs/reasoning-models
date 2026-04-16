import ray
from ray import serve

from gpu_inference.api import deployment

serve.start(http_options={"host": "0.0.0.0", "port": 8000})
serve.run(deployment, blocking=True)
