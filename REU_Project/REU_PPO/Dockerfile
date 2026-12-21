FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REU_TESTBED_CONFIG=/app/config/testbed.yaml \
    REU_EXECUTION_MODE=testbed

WORKDIR /app
COPY REU_PPO/requirements-scheduler.txt ./requirements-scheduler.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu \
    && pip install --no-cache-dir -r requirements-scheduler.txt

COPY config ./config
COPY monitoring ./monitoring
COPY prediction ./prediction
COPY topology ./topology
COPY optimization ./optimization
COPY scheduling ./scheduling
COPY execution ./execution
COPY models ./models
COPY REU_GRU_GAT_MILP ./REU_GRU_GAT_MILP
COPY REU_PPO/reu_scheduler.py ./REU_PPO/reu_scheduler.py

WORKDIR /app/REU_PPO
EXPOSE 5001
CMD ["uvicorn", "reu_scheduler:app", "--host", "0.0.0.0", "--port", "5001"]
