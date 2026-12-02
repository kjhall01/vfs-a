"""Version selection and integrity are independent of numerical tolerances."""
import hashlib
import importlib.util
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def policy():
    spec = importlib.util.spec_from_file_location('references', ROOT/'tests/regression/regression_references.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_versions_are_explicit_and_historical_bytes_are_preserved():
    p = policy()
    with pytest.raises(ValueError, match='Unknown'):
        p.reference_path('latest')
    assert hashlib.sha256(p.reference_path('historical-v1').read_bytes()).hexdigest() == '00219b583824ef19c15ba8ffae4a2394942c072a260f73337ab22a3b418d7716'
    assert p.reference_path('corrected-gibbs-v1').name == 'corrected_gibbs_v1.pt'


@pytest.mark.parametrize("version", ["historical-v1", "corrected-gibbs-v1"])
def test_corrupted_reference_rejected_before_comparison(tmp_path, version):
    references = policy()
    name = references.reference_path(version).relative_to(references.ROOT)
    references.ROOT = tmp_path
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        references.load_reference(version)
