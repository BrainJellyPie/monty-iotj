"""Folders of the project. The variable MONTY_WORK selects another place for the raw files, the intermediate files, and the results."""

import os

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
FILTERS = os.path.join(CODE, "filters.json")
WORK = os.path.abspath(os.environ.get("MONTY_WORK", os.path.join(ROOT, "work")))
CACHE = WORK + "/cache"
RESULTS = WORK + "/results"
os.makedirs(CACHE, exist_ok=True)
os.makedirs(RESULTS + "/figures", exist_ok=True)
