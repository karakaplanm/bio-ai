.PHONY: data qc model figures readme test all

data:
    PYTHONPATH=src python -m ibdresp.harmonize

qc:
    PYTHONPATH=src python -m ibdresp.qc

model:
    PYTHONPATH=src python -m ibdresp.models

figures:
    PYTHONPATH=src python -m ibdresp.biology_and_plots

readme:
    PYTHONPATH=src python -m ibdresp.build_readme

test:
    PYTHONPATH=src pytest -v

all: data qc model figures readme test
