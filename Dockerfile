# Container for the triage API (e.g. for App Runner / ECS). Credentials come from the
# task/instance IAM role at runtime - nothing secret is baked into the image.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY ml/pipeline ./ml/pipeline
ENV ML_BACKEND=sagemaker FM_PROVIDER=bedrock ENABLE_FAULT_INJECTION=false
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
