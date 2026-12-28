PY=python
STAGES=src.ingestion.generate_synthetic src.ingestion.ingest_resumes src.validation.validate_raw \
 src.preprocessing.clean_text src.preprocessing.build_structured src.alignment.align \
 src.preprocessing.split src.validation.validate_final src.fusion.embed src.evaluation.baselines

pipeline:            ## une seule commande : tout reconstruire
	dvc repro

ci:                  ## pipeline sur échantillon réduit, sans DVC
	@for m in $(STAGES); do PARAMS=configs/params_ci.yaml $(PY) -m $$m || exit 1; done

test:
	pytest -q

lint:
	ruff check .
