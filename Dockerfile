# API image. Ingestion, embedding and the council are not run here -- they are
# batch jobs with very different resource profiles, and bundling them would make
# the web image carry a model runtime it never uses.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends libpq5 gcc libpq-dev \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt \
 && apt-get purge -y gcc libpq-dev && apt-get autoremove -y

COPY api/ ./api/
COPY migrations/ ./migrations/

# Non-root. The container has no reason to be able to write to its own code.
RUN useradd --create-home --uid 10001 redress
USER redress

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; \
      sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

# Migrations are deliberately NOT run on boot: two replicas starting together
# would race, and a schema change should be a decision, not a side effect of a
# deploy. Run `python -m api.migrate` as a release step.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
