# ATLAS environment setup.
#
# Two mutually-exclusive frontend virtualenvs (the two HGQ frontends cannot coexist — one
# downgrades Keras/TensorFlow for the other):
#
#   make venv         -> .venv         Keras-3 / HGQ2 frontend  (hls4ml-gemm[testing-keras3])
#   make venv-keras2  -> .venv-keras2  legacy Keras-2 frontend  (hls4ml-gemm[testing-keras2])
#
# Each venv also carries the gemm-ip-gen backend (its only dependency is numpy, already present
# in both frontends), so no separate generator venv is needed — run_atlas_flow invokes the
# generator with the active interpreter.
#
# The EDA toolchain (Catapult / Vitis / VTR) is provided by your shell, not by these venvs.
#
# PYTHON must be a CPython >= 3.10.

PYTHON ?= python3
VENV3  := .venv
VENV2  := .venv-keras2

.PHONY: help setup venv venv-keras2 clean-venvs

help:
	@echo "make setup        - $(VENV3) (add KERAS2=1 to also build $(VENV2))"
	@echo "make venv         - create $(VENV3) (Keras-3 / HGQ2 frontend + gemm-ip-gen)"
	@echo "make venv-keras2  - create $(VENV2) (legacy Keras-2 frontend + gemm-ip-gen)"
	@echo "make clean-venvs  - remove $(VENV3) and $(VENV2)"

# One-shot setup: build the Keras-3/HGQ2 venv. The legacy
# Keras-2 venv is built only when KERAS2 is passed (e.g. `make setup KERAS2=1`).
# Prerequisites run left-to-right, so do not run this with -j.
SETUP_DEPS := venv
ifdef KERAS2
SETUP_DEPS += venv-keras2
endif

setup: $(SETUP_DEPS)
	@echo "setup complete: $(SETUP_DEPS)"

# Keras-3 / HGQ2. Install the testing-keras3 stack (provides keras/tensorflow), then override
# its PyPI hgq2 with the editable HGQ2/ package so local HGQ2 work is what runs. The editable
# install uses --no-deps: HGQ2's pyproject pins keras>=3.15 (needs Python>=3.11), but it runs
# fine on the keras that testing-keras3 pulls, so we skip its dep resolution. Finally the
# gemm-ip-gen backend (numpy-only).
venv:
	test -d $(VENV3) || $(PYTHON) -m venv $(VENV3)
	$(VENV3)/bin/pip install --upgrade pip
	$(VENV3)/bin/pip install -e "./hls4ml-gemm[testing-keras3]"
	$(VENV3)/bin/pip install -e ./HGQ2 --no-deps
	$(VENV3)/bin/pip install -e ./gemm-ip-gen

# Legacy Keras-2: the testing-keras2 stack (qkeras + HGQ v1 + tensorflow<=2.14.1) + gemm-ip-gen.
# Deliberately does NOT install HGQ2 (mutually exclusive with the v1 hgq frontend).
venv-keras2:
	test -d $(VENV2) || $(PYTHON) -m venv $(VENV2)
	$(VENV2)/bin/pip install --upgrade pip
	$(VENV2)/bin/pip install -e "./hls4ml-gemm[testing-keras2]"
	$(VENV2)/bin/pip install pyparsing   # QKeras imports it but does not declare the dep
	$(VENV2)/bin/pip install -e ./gemm-ip-gen

clean-venvs:
	rm -rf $(VENV3) $(VENV2)
