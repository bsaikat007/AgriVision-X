import numpy as np

def compute_statistics(indices: dict) -> dict:
    """
    Computes summary statistics for each index and overall vegetation insights.
    """
    stats = {}
    for name, data in indices.items():
        stats[name] = {
            "mean": float(np.mean(data)),
            "std": float(np.std(data)),
            "min": float(np.min(data)),
            "max": float(np.max(data)),
            "median": float(np.median(data))
        }
    
    # Simple coverage estimate based on GLI threshold (example threshold 0.1)
    if "GLI" in indices:
        coverage = np.sum(indices["GLI"] > 0.1) / indices["GLI"].size
        stats["coverage_percentage"] = float(coverage * 100)
    
    # Harvest readiness (heuristic based on MGRVI and TGI)
    if "MGRVI" in indices and "TGI" in indices:
        # Placeholder maturity logic
        maturity_score = np.mean(indices["MGRVI"]) * 0.7 + np.mean(indices["TGI"]) / 100 * 0.3
        stats["maturity_index"] = float(maturity_score)
        stats["harvest_ready"] = bool(maturity_score > 0.5)

    return stats
