"""Run the fresh Chinese wording audit with answer-distilled replacement layers."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import deepseek_spora_independent_route_audit as audit

audit.CANDIDATE_SOURCE = ROOT/'runs/deepseek-spora-memory-answer-distill-v4-20261111'
audit.OUTPUT = ROOT/'runs/deepseek-spora-independent-route-audit-v5-20261111.json'

if __name__ == '__main__':
    audit.run()
