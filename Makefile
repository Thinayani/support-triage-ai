PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: setup data pipeline-local gate-fail-test approve test lint run demo pipeline-cloud deploy smoke rollback-dryrun cleanup

setup:            ## create venv and install dependencies
	python3 -m venv .venv
	$(PIP) install -r requirements.txt -r requirements-dev.txt

data:             ## regenerate the synthetic dataset (fabricated PII only)
	$(PY) data/generate_synthetic_tickets.py --n 3000 --seed 42

pipeline-local:   ## preprocess -> train -> evaluate -> gate -> register (local registry)
	$(PY) ml/local_pipeline.py

gate-fail-test:   ## a deliberately weak model must be REJECTED by the gate (exit code 2)
	-$(PY) ml/local_pipeline.py --max-features 8 --c 0.01; echo "exit code: $$?"

approve:          ## manual approval in the local registry, e.g. make approve V=1
	$(PY) ml/local_pipeline.py --approve $(V)

test:
	$(PY) -m pytest -v

lint:
	.venv/bin/ruff check .

run:              ## start the API (reads .env)
	set -a; [ -f .env ] && . ./.env; set +a; .venv/bin/uvicorn app.main:app --port 8000

demo:             ## scripted FM safety + failure-handling demo against the running API
	set -a; [ -f .env ] && . ./.env; set +a; $(PY) scripts/demo.py

pipeline-cloud:   ## run the SageMaker pipeline (needs AWS credentials + .env)
	set -a; . ./.env; set +a; $(PY) ml/run_pipeline.py --wait

deploy:           ## deploy latest Approved package to ENDPOINT_NAME
	set -a; . ./.env; set +a; cd deploy && ../$(PY) deploy_endpoint.py

smoke:
	set -a; . ./.env; set +a; cd deploy && ../$(PY) smoke_test.py

rollback-dryrun:
	set -a; . ./.env; set +a; cd deploy && ../$(PY) rollback.py

cleanup:          ## delete endpoints/configs/models tagged project=support-triage
	set -a; . ./.env; set +a; cd deploy && ../$(PY) cleanup.py --yes --include-pipeline --include-registry --empty-bucket
