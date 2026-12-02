"""Frozen output tensors used by the regression tests."""
import hashlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1] / "fixtures"
REFERENCES = {
    "historical-v1": ("checkpoint54.pt", "00219b583824ef19c15ba8ffae4a2394942c072a260f73337ab22a3b418d7716"),
    "corrected-gibbs-v1": ("corrected-gibbs-v1/corrected_gibbs_v1.pt", "48503c853dce8a1ddfc650a8191d49ee421ca010cbc24add6b8c177a284d3fab"),
}
VERSIONS = tuple(REFERENCES)


def reference_path(version):
    if version not in REFERENCES:
        raise ValueError("Unknown regression reference version: " + version)
    name, digest = REFERENCES[version]
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{version} fixture hash differs")
    return path


def load_reference(version):
    return torch.load(reference_path(version), map_location="cpu", weights_only=True)
