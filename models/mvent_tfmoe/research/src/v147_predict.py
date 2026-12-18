"""Target-blind predictions, immutable outputs, mandatory cold replay."""
import os
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from v147_model import FirstTransitionModel, ROOT, torch
from v145_inputs import Inputs, INPUT_SEAL
from v145_integrity import verify_seal, sha, read_json, write_json, new_directory, seal

def runtime_binding(context):
    verify_seal(ROOT, "CODE.SEAL.json", context["code_seal_sha256"],
                required=("EXECUTION_CONTRACT.json", "VENDOR_PROVENANCE.json"))
    if sha(ROOT / "EXECUTION_CONTRACT.json") != context["contract_sha256"]:
        raise ValueError("Runtime contract mismatch")

def data_batch(data, ix, stats, device, arm):
    return data.batch(ix, stats, "V145S_SNAPSHOT" if arm == "SNAPSHOT" else "V145A_PATH", device, False)

def table(model, data, ix, stats, device="cpu", batch_size=8):
    if not len(ix):
        raise ValueError("Empty predictions")
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(ix), batch_size):
            jj = ix[start:start+batch_size]
            b = data_batch(data, jj, stats, device, model.config["arm"])
            record = data.frame.iloc[jj].reset_index(drop=True).copy()
            for calibrated, prefix in ((True, ""), (False, "raw_")):
                out = model(b, calibrated)
                for h in (8, 16, 24):
                    record[prefix + f"risk_firstdeparture{h}"] = out["risk_first"][:, h-1].cpu().numpy()
                    for k in range(4):
                        record[prefix + f"risk_firstdestination_state{k}_{h}"] = out["destination_cumulative"][:, h-1, k].cpu().numpy()
            record["arm"] = model.config["arm"]
            parts.append(record)
    return pd.concat(parts, ignore_index=True)

def cold_load(folder, expected):
    folder = Path(folder)
    meta = verify_seal(folder, "MODEL.SEAL.json", expected,
                       required=("model.pt", "MODEL_CONFIG.json", "STATS.json", "CONTEXT.json"))
    context = read_json(folder / "CONTEXT.json")
    if any(context[k] != meta[k] for k in context):
        raise ValueError("Model context differs from seal")
    runtime_binding(context)
    model = FirstTransitionModel(**read_json(folder / "MODEL_CONFIG.json"))
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    model.set_stage("locked")
    return model, read_json(folder / "STATS.json"), context

def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("predict", "replay"))
    for k in ("inputs", "model", "model-seal", "output"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--probe")
    p.add_argument("--expected")
    a = p.parse_args()
    torch.set_num_threads(1)
    model, stats, context = cold_load(a.model, a.model_seal)
    data = Inputs(a.inputs)
    if a.command == "replay":
        ix = np.asarray(read_json(a.probe)["indices"], int)
    elif data.database == "eicu":
        if context["fold"] != -1:
            raise ValueError("External requires production fit")
        ix = np.arange(len(data.frame))
    else:
        rows = set(context["held_row_ids"])
        if not rows:
            raise ValueError("No internal held role")
        ix = np.flatnonzero(data.frame.row_id.isin(rows).to_numpy())
        if set(data.frame.row_id.iloc[ix]) != rows:
            raise ValueError("Held row mismatch")
    result = table(model, data, ix, stats, batch_size=1 if a.command == "replay" else 8)
    output = new_directory(a.output)
    if a.command == "replay":
        expected = pd.read_parquet(a.expected)
        if result.row_id.tolist() != expected.row_id.tolist():
            raise ValueError("Replay identity")
        columns = [c for c in result if c.startswith(("risk_", "raw_"))]
        delta = float(np.max(np.abs(result[columns].to_numpy() - expected[columns].to_numpy())))
        if not np.allclose(result[columns], expected[columns], atol=3e-6, rtol=1e-5):
            raise ValueError(f"Replay mismatch {delta}")
        write_json(output / "REPLAY.json", dict(status="PASS", max_abs=delta, targets_opened=False))
        seal(output, "REPLAY.SEAL.json")
    else:
        result.to_parquet(output / "predictions.parquet", index=False)
        write_json(output / "RECEIPT.json", dict(model_seal_sha256=a.model_seal, input_seal_sha256=INPUT_SEAL,
                   database=data.database, arm=model.config["arm"], rows=len(result), targets_opened=False))
        seal(output, "PREDICTION.SEAL.json")

if __name__ == "__main__":
    main()

