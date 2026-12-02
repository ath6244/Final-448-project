from .config import ROOT


def run_dirs(run_name: str):
    """'main' writes to results/ and figures/; any other run to results/<name>/ and figures/<name>/."""
    if run_name == "main":
        return ROOT / "results", ROOT / "figures"
    return ROOT / "results" / run_name, ROOT / "figures" / run_name
