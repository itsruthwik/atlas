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
# PYTHON must be one of the CPython versions in PYTHON_VERSIONS, the ones the artifact was tested
# with; the check below stops setup on any other version. Point PYTHON at another interpreter if
# your default python3 is outside that range (e.g. `make setup PYTHON=python3.12`).

PYTHON_VERSIONS := 3.10 3.11 3.12
PYTHON ?= python3

# VTR 9.0.0 is a git submodule; `make vtr` fetches and builds it. VTR_JOBS sets the build parallelism.
VTR_DIR  := vtr/vtr-verilog-to-routing
VTR_JOBS ?= $(shell nproc)
VENV3  := .venv
VENV2  := .venv-keras2

# Paper experiments (smoke, fig5, table3-hls, table3-rtl). VTR_ROOT defaults to the submodule that
# `make vtr` builds; JOBS is how many runs go in parallel (each VPR run uses up to 8 threads).
VTR_ROOT ?= $(CURDIR)/$(VTR_DIR)
export VTR_ROOT
JOBS ?= 4
RUN_RF1 := $(VENV3)/bin/python experiments/run_rf1.py
RUN_RTL := $(VENV3)/bin/python experiments/rtl-baseline/run_rtl.py

.PHONY: help setup venv venv-keras2 test clean-venvs check-python vtr smoke fig5 table3-hls table3-rtl

help:
	@echo "make setup        - $(VENV3) (add KERAS2=1 to also build $(VENV2))"
	@echo "make venv         - create $(VENV3) (Keras-3 / HGQ2 frontend + gemm-ip-gen)"
	@echo "make venv-keras2  - create $(VENV2) (legacy Keras-2 frontend + gemm-ip-gen)"
	@echo "make vtr          - fetch and build VTR 9.0.0 in $(VTR_DIR), then: export VTR_ROOT=\$$PWD/$(VTR_DIR)"
	@echo "make smoke        - one layer on one flow and one RTL baseline, to check the installation"
	@echo "make fig5         - layer-level benchmarks (Figure 5); JOBS=N runs in parallel (default $(JOBS))"
	@echo "make table3-hls   - full models through hls4ml and ATLAS (Table 3)"
	@echo "make table3-rtl   - full models as handwritten RTL (Table 3)"
	@echo "make test         - run the gemm-ip-gen test suite in $(VENV3) (tool-dependent tests skip)"
	@echo "make clean-venvs  - remove $(VENV3) and $(VENV2)"

# One-shot setup: build the Keras-3/HGQ2 venv. The legacy
# Keras-2 venv is built only when KERAS2 is passed (e.g. `make setup KERAS2=1`).
# Prerequisites run left-to-right, so do not run this with -j.
SETUP_DEPS := venv
ifdef KERAS2
SETUP_DEPS += venv-keras2
endif

check-python:
	@command -v $(PYTHON) >/dev/null 2>&1 || { \
	  echo "ERROR: '$(PYTHON)' not found. ATLAS needs CPython $(PYTHON_VERSIONS); pass PYTHON=/path/to/python."; exit 1; }
	@v=$$($(PYTHON) -c 'import sys; print("%d.%d" % sys.version_info[:2])'); \
	case " $(PYTHON_VERSIONS) " in *" $$v "*) ;; *) \
	  echo "ERROR: $(PYTHON) is Python $$v, but ATLAS is tested with CPython $(PYTHON_VERSIONS). Pass PYTHON=/path/to/python."; exit 1;; esac

setup: $(SETUP_DEPS)
	@echo "setup complete: $(SETUP_DEPS)"

# Keras-3 / HGQ2. Install the testing-keras3 stack (provides keras/tensorflow), then override
# its PyPI hgq2 with the editable HGQ2/ package so local HGQ2 work is what runs. The editable
# install uses --no-deps: HGQ2's pyproject pins keras>=3.15 (needs Python>=3.11), but it runs
# fine on the keras that testing-keras3 pulls, so we skip its dep resolution. Finally the
# gemm-ip-gen backend (numpy-only). Third-party versions are pinned by constraints.txt.
venv: check-python
	test -d $(VENV3) || $(PYTHON) -m venv $(VENV3)
	$(VENV3)/bin/pip install --upgrade pip
	$(VENV3)/bin/pip install -c constraints.txt -e "./hls4ml-gemm[testing-keras3]"
	$(VENV3)/bin/pip install -e ./HGQ2 --no-deps
	$(VENV3)/bin/pip install -c constraints.txt -e ./gemm-ip-gen

# Legacy Keras-2: the testing-keras2 stack (qkeras + HGQ v1 + tensorflow<=2.14.1) + gemm-ip-gen.
# Deliberately does NOT install HGQ2 (mutually exclusive with the v1 hgq frontend).
venv-keras2: check-python
	test -d $(VENV2) || $(PYTHON) -m venv $(VENV2)
	$(VENV2)/bin/pip install --upgrade pip
	$(VENV2)/bin/pip install -e "./hls4ml-gemm[testing-keras2]"
	$(VENV2)/bin/pip install pyparsing   # QKeras imports it but does not declare the dep
	$(VENV2)/bin/pip install -e ./gemm-ip-gen

# VTR 9.0.0 (the submodule commit). Builds VPR, parmys/Yosys and ABC with VTR's own Makefile, then
# creates the <VTR_ROOT>/.venv that vtr/run_vtr.py uses to run VTR's flow script. Needs cmake,
# a C++17 compiler, bison, flex and pkg-config (see $(VTR_DIR)/install_apt_packages.sh).
# CMAKE_POLICY_VERSION_MINIMUM lets CMake 4 configure the bundled libraries that still declare
# an older minimum; earlier CMake versions ignore it. VPR_USE_EZGL=off builds VPR without its
# GTK graphics, which the batch flow does not use. The build is entered with `cd` (not
# `make -C`) because VTR's Makefile takes its source directory from $$PWD.
vtr: check-python
	git submodule update --init --depth 1 $(VTR_DIR)
	git -C $(VTR_DIR) submodule update --init --depth 1   # VTR's own: libcatch2, sockpp
	cd $(VTR_DIR) && $(MAKE) -j$(VTR_JOBS) CMAKE_PARAMS="-DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DVPR_USE_EZGL=off"
	test -d $(VTR_DIR)/.venv || $(PYTHON) -m venv $(VTR_DIR)/.venv
	$(VTR_DIR)/.venv/bin/pip install --upgrade pip
	$(VTR_DIR)/.venv/bin/pip install prettytable lxml psutil
	@echo "VTR built. Set: export VTR_ROOT=$(CURDIR)/$(VTR_DIR)"

# Paper experiments. Results: experiments/runs/<design>/prj_<flow>/results.json and
# experiments/rtl-baseline/runs/<model>/<arch>/results.json (see README.md).
smoke:
	$(RUN_RF1) --designs fc --flows catapult-cmvu
	$(RUN_RTL) --models mlp --archs sop4

fig5:
	$(RUN_RF1) --designs fc,conv1d,conv2d,attention --jobs $(JOBS)

table3-hls:
	$(RUN_RF1) --designs mlp,cnn,transformer --jobs $(JOBS)

table3-rtl:
	$(RUN_RTL) --jobs $(JOBS)

# gemm-ip-gen unit tests. Tests that need Catapult, Vivado xsim or Icarus Verilog skip when the
# tool is absent; the cmvu / sop4 RTL tests do not compile under Icarus Verilog 11.
test:
	$(VENV3)/bin/pip install -e "./gemm-ip-gen[dev]"
	cd gemm-ip-gen && ../$(VENV3)/bin/python -m pytest -q tests

clean-venvs:
	rm -rf $(VENV3) $(VENV2)
