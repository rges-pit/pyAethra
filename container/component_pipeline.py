import os

from pyAethra.config import load_config
from pyAethra.io import load_and_run


def pipeline_function(input_dictionary):
    data_path = input_dictionary["data_path"]
    config = load_config(input_dictionary["config_path"])

    # Write alerts and the run log to folders that are mounted to your Mac
    config["alert_dir"] = "alerts"
    config["log_dir"] = "log"

    results = load_and_run(data_path, config)

    counts = results["label"].value_counts()
    return {
        "data_path": data_path,
        "n_objects": int(len(results)),
        "counts": {label: int(n) for label, n in counts.items()},
        "alert_files": sorted(os.listdir("alerts")),
        "log_path": results.attrs["log_path"],
    }