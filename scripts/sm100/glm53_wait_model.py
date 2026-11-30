"""Wait on the CPU for the checkpoint mount before starting a BS64 cohort."""

import json
import sys
import time
from pathlib import Path


def check_model(model):
    # The GPU launcher verifies the pinned config and index digests before use.
    # An accessible mount root alone is insufficient for sharded 3FS checkpoints.
    (model / "config.json").read_bytes()
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    shards = sorted(set(index["weight_map"].values()))
    if not shards:
        raise ValueError("empty checkpoint shard index")
    for name in shards:
        with (model / name).open("rb", buffering=0) as shard:
            if not shard.read(1):
                raise ValueError(f"empty checkpoint shard: {name}")
    return len(shards)


if __name__ == "__main__":
    model = Path(sys.argv[1])
    if not model.is_absolute():
        sys.exit("GLM_MODEL must be an absolute checkpoint path")
    while True:
        print(f"[storage] {time.strftime('%F %T')} checking {model} on CPU", flush=True)
        try:
            count = check_model(model)
        except PermissionError as error:
            sys.exit(f"checkpoint permission denied: {error}")
        except OSError as error:
            print(f"[storage] {error}; waiting 60 s before retry", flush=True)
            time.sleep(60)
        else:
            print(f"[storage] {count} weight shards readable", flush=True)
            break
