"""BioAstra Sentinel - autonomous crew-health triage for deep-space missions."""
__version__ = "0.1.0"

from bioastra import features, detect, triage, comms
from bioastra.simulate import SimResult, generate, expand_labels, to_bundle_json
from bioastra.ingest import ingest, ingest_records, IngestResult

__all__ = [
    # Core modules
    "features",
    "detect",
    "triage",
    "comms",
    # Top-level APIs
    "ingest",
    "ingest_records",
    "generate",
    "expand_labels",
    "to_bundle_json",
    "IngestResult",
    "SimResult",
]
