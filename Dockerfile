ARG VLLM_BASE_IMAGE=nvcr.io/nvidia/vllm:26.05.post1-py3
FROM ${VLLM_BASE_IMAGE}

# Same image tag/optional audio dependency as the source project's serving setup.
# The historical results did not capture an immutable container image digest.
RUN python -m pip install --no-cache-dir --no-deps "av==18.1.0"
