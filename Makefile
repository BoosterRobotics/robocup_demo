# Workstation checks only. Robot builds and deployment use ./build.sh.
PYTHON ?= python3
BUILD_DIR ?= build/checks

.PHONY: help check test demo assets studio-check

help:
	@echo "make check         Validate the checkout and run offline Studio tests"
	@echo "make test          Build and run all CPU tests (BUILD_DIR=build/checks)"
	@echo "make demo          Replay play-ball decisions against the reference output"
	@echo "make assets        Require all Git LFS objects and verify their checksums"
	@echo "make studio-check  Check local inputs for the Studio K1 Demo"

check:
	$(PYTHON) -B scripts/check_repository.py
	$(PYTHON) -B -m unittest discover -s tests/studio

test:
	./scripts/test.sh --build-dir "$(BUILD_DIR)"

demo:
	./scripts/test.sh --build-dir "$(BUILD_DIR)" -- -R play_ball_replay

assets:
	$(PYTHON) -B scripts/check_repository.py --require-assets

studio-check:
	./studio/build.sh --home-only --check
