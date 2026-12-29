# Workstation targets only. None of these connect to or control a robot.
PYTHON ?= python3
RUFF ?= ruff
MOTION_BUILD ?= build/ci-motion
JOBS ?= 2
# Keep the public entry points and the decision pipeline consistently formatted.
PIPELINE = scripts/examples scripts/internal/repo/check_repo.py scripts/internal/repo/repo_docs.py \
	src/strategy.py src/five_player_strategy.py src/match src/framework/diagnostics \
	src/framework/perception/brain/strategy/adapter.py \
	src/framework/perception/brain/strategy/match_frame.py \
	src/framework/perception/brain/strategy/policy.py

.PHONY: help demo check lint motion-build assets

help:
	@echo "make demo         Run a shot, a stop and two kickoff scenarios (Python 3.10)"
	@echo "make check        Check this Git checkout and run both examples"
	@echo "make lint         Check Python with Ruff"
	@echo "make motion-build Build standalone C++ motion (CMake, Eigen, yaml-cpp)"
	@echo "make assets       Verify the full distribution, including LFS file contents"

demo:
	$(PYTHON) -BS -m scripts.examples.decision
	$(PYTHON) -BS -m scripts.examples.kickoff

check:
	$(PYTHON) -BS scripts/internal/repo/check_repo.py
	$(PYTHON) -BS -m unittest discover -s scripts/internal/repo -p 'test_*.py'
	$(MAKE) demo

lint:
	$(RUFF) check src scripts
	$(RUFF) check --select I $(PIPELINE)
	$(RUFF) format --check $(PIPELINE)

motion-build:
	cmake -S motion/bhuman_motion -B "$(MOTION_BUILD)" -DBHUMAN_MOTION_STANDALONE=ON \
		-DBHUMAN_MOTION_BUILD_RUNNER=OFF -DBHUMAN_MOTION_BUILD_SIM_BRIDGE=ON
	cmake --build "$(MOTION_BUILD)" --parallel $(JOBS)

assets:
	$(PYTHON) -BS scripts/internal/repo/check_repo.py --assets
