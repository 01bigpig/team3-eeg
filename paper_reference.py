"""Read Xue et al.'s Table 7 inputs and their pinned reference implementation."""

import importlib.util
import json, os, re
from pathlib import Path
from classification import ROOT as PROJECT, seed_all

ROOT = PROJECT / "paper_reproduction"
COMMIT = "b8d85cfd22d8922273de4c094b9829aa1252ed8f"
REFERENCE = Path(os.environ.get("EEG_TABLE7_CODE", ROOT / "reference"))


def import_reference(name, filename):
    source = REFERENCE / filename
    if not source.is_file():
        raise FileNotFoundError(
            f"Supply the pinned authors' technical_validate folder via EEG_TABLE7_CODE: {source}"
        )
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Dataset = import_reference("paper_dataset", "dataset_iva23.py").Dataset_iva23
Model = import_reference("paper_fc", "model/model_fc.py").ModelFC
reference_train = import_reference("paper_train", "train.py").train


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def input_manifest():
    folders = (
        [Path(os.environ["EEG_TABLE7_DATA"])]
        if "EEG_TABLE7_DATA" in os.environ
        else [PROJECT / "data" / "ds005589", ROOT / "data_extra" / "ds005589"]
    )
    files = {}
    pattern = re.compile(r"sub-(\d+)_ses-(\d+)_task-lowSpeed_run-(\d+)_1000Hz\.npy$")
    for folder in folders:
        for x in folder.rglob("*_task-lowSpeed_run-*_1000Hz.npy"):
            match = pattern.fullmatch(x.name)
            if not match or not x.with_suffix(".json").is_file():
                continue
            sub, ses, run = map(int, match.groups())
            for path in [x, x.with_suffix(".json")]:
                key = (sub, ses, run, path.suffix)
                if key in files:
                    raise ValueError(f"Duplicate Table 7 input: {path}")
                files[key] = dict(
                    subject=sub,
                    session=ses,
                    run=run,
                    path=path.name,
                    local_path=str(path),
                )
    rows = [files[k] for k in sorted(files)]
    if len(rows) != 800:
        raise ValueError(
            f"Expected 400 EEG runs and 400 labels, found {len(rows)} files; see README."
        )
    return dict(
        files=rows,
        files_verified=len(rows),
        sessions=len({(r["subject"], r["session"]) for r in rows}),
    )


# Published Table 7 session scores (percent), ordered by subject and session.
TABLE7 = {
    1: [8.0, 9.0],
    2: [10.0, 8.0, 9.0, 9.0, 16.0],
    3: [10.0, 7.0, 11.0, 11.0, 10.0],
    4: [14.0, 11.0],
    5: [8.0, 12.0, 13.0, 17.0, 14.0],
    6: [9.0, 13.0],
    7: [11.0],
    8: [6.0, 11.0],
    9: [14.0, 8.0, 8.0, 13.0, 10.0],
    10: [8.0],
    11: [12.0, 14.0, 12.0],
    12: [11.0],
    13: [14.0],
    14: [10.0, 6.0, 10.0, 10.0, 14.0],
    15: [11.0, 12.0, 9.0, 7.0, 10.0],
    16: [10.0],
    17: [10.0, 12.0, 10.0, 12.0, 9.0],
    18: [13.0, 10.0, 7.0],
    19: [13.0, 10.0, 10.0, 9.0, 11.0],
    20: [12.0, 9.0, 17.0, 13.0, 12.0],
    21: [12.0, 13.0, 12.0],
    22: [17.0, 10.0, 10.0],
    23: [11.0, 7.0, 11.0, 11.0, 15.0],
    24: [8.0, 10.0, 8.0, 10.0, 9.0],
    25: [11.0],
    26: [7.0, 10.0, 14.0, 11.0, 11.0],
    27: [10.0],
    28: [14.0, 13.0, 9.0, 12.0, 10.0],
    29: [8.0, 9.0, 13.0, 16.0, 10.0],
    30: [10.0],
    31: [10.0],
    32: [10.0],
}
