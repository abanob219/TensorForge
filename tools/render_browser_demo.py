#!/usr/bin/env python3
"""Export only trusted native inference parameters into the existing offline demo."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

def export(checkpoint: Path) -> dict:
    raw = checkpoint.read_bytes()
    lines = iter(raw.decode("ascii").splitlines())
    assert next(lines) == "TENSORFORGE_CHECKPOINT_1", "unexpected checkpoint header"
    config = dict(zip(("vocab", "context", "dim", "heads", "hidden", "layers", "steps"),
                      map(int, next(lines).split()), strict=True))
    assert tuple(config.values())[:6] == (13, 9, 24, 3, 48, 1), "demo requires default architecture"
    count = int(next(lines))
    assert count == 18
    dimensions = {"token_embedding": (13, 24), "position_embedding": (9, 24),
                  "block0.ln1_gamma": (1, 24), "block0.ln1_beta": (1, 24),
                  "block0.query": (24, 24), "block0.key": (24, 24), "block0.value": (24, 24),
                  "block0.out": (24, 24), "block0.ln2_gamma": (1, 24), "block0.ln2_beta": (1, 24),
                  "block0.ff_in": (24, 48), "block0.ff_bias": (1, 48),
                  "block0.ff_out": (48, 24), "block0.out_bias": (1, 24),
                  "final_gamma": (1, 24), "final_beta": (1, 24),
                  "lm_head": (24, 13), "lm_bias": (1, 13)}
    params = {}
    for _ in range(count):
        name, rows, cols = next(lines).split()
        rows, cols = int(rows), int(cols)
        assert dimensions.pop(name) == (rows, cols), name
        values = [float(v) for v in next(lines).split()]
        assert len(values) == rows * cols and all(math.isfinite(v) for v in values), name
        params[name] = values
        for is_variance in (False, True):
            state = [float(v) for v in next(lines).split()]
            assert len(state) == len(values) and all(math.isfinite(v) and (not is_variance or v >= 0) for v in state), name
    assert not dimensions and not list(lines), "unexpected checkpoint contents"
    assert sum(map(len, params.values())) == 5677
    return {"config": config, "source_checkpoint_sha256": hashlib.sha256(raw).hexdigest(), "parameters": params}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "build/demo.ckpt")
    parser.add_argument("--html", type=Path, default=ROOT / "docs/index.html")
    args = parser.parse_args()
    model = export(args.checkpoint)
    pattern = re.compile(r'(<script type="application/json" id="checkpoint">).*?(</script>)', re.S)
    payload = json.dumps(model, separators=(",", ":"), allow_nan=False)
    result, matches = pattern.subn(lambda m: m[1] + payload + m[2], args.html.read_text(), count=1)
    if matches != 1:
        raise ValueError("checkpoint slot not found")
    args.html.write_text(result)
    print(f"Embedded 5,677 inference weights; source SHA256={model['source_checkpoint_sha256']}")

if __name__ == "__main__":
    main()
