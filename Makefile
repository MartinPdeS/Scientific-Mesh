.DEFAULT_GOAL := check
PYTHON ?= python3
RELEASE_KIND := $(filter major minor patch,$(MAKECMDGOALS))

.PHONY: help coverage clean readme-check editable test check quality docs build readme release-check tag release major minor patch

help:
	@echo "Development: editable quality test coverage check docs build clean"
	@echo "Maintenance: readme readme-check release-check tag release"

coverage:
	$(PYTHON) -m pytest --cov=scientific_mesh --cov-report=term-missing --cov-report=xml:coverage.xml

clean:
	$(RM) -r build dist htmlcov .pytest_cache .ruff_cache .coverage coverage.xml

editable:
	$(PYTHON) -m pip install --group dev -e ".[testing,documentation]"

test:
	$(PYTHON) -m pytest

check: quality test release-check
	$(PYTHON) tools/check_wheel.py

quality: readme-check
	$(PYTHON) -m ruff check scientific_mesh tests tools

readme-check:
	$(PYTHON) -m martinpdes_maintenance.cli readme --check

docs:
	$(PYTHON) -m sphinx -W --keep-going -b html docs/source build/docs

build:
	$(PYTHON) -m build
	$(PYTHON) -m twine check --strict dist/*

readme:
	$(PYTHON) -m martinpdes_maintenance.cli readme

release-check:
	$(PYTHON) -m martinpdes_maintenance.cli check $(if $(VERSION),--version $(VERSION),)

tag:
	$(PYTHON) -m martinpdes_maintenance.cli tag "$(VERSION)"

release:
	@test "$(words $(RELEASE_KIND))" -eq 1 || { echo "usage: make release [patch|minor|major]" >&2; exit 2; }
	@set -eu; release_tag="$$($(PYTHON) -m martinpdes_maintenance.cli next $(RELEASE_KIND))"; \
	$(PYTHON) -m martinpdes_maintenance.cli tag "$$release_tag"; \
	git push origin HEAD "refs/tags/$$release_tag"

major minor patch:
	@:
