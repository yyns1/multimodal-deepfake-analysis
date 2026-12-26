"""Run the fusion step without video, cloud services or external packages."""
import argparse
import json
import math
from pathlib import Path

PARAMS = json.loads((Path(__file__).resolve().parents[1] / "results/08d/model.json").read_text())


def combine(video, audio, margin):
    if not (0 <= video <= 1 and 0 <= audio <= 1 and math.isfinite(margin)):
        raise ValueError("Use probabilities in [0, 1] and a finite alignment margin.")
    inputs = (video, audio, margin)
    z = [(x - m) / s for x, m, s in zip(inputs, PARAMS["center"], PARAMS["scale"])]
    logit = PARAMS["bias"] + sum(v * w for v, w in zip(z, PARAMS["beta"]))
    e = math.exp(-abs(logit))
    return (1 if logit >= 0 else e) / (1 + e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "audio", "margin"):
        parser.add_argument(key, type=float)
    args = parser.parse_args()
    score = combine(args.video, args.audio, args.margin)
    print(f"Fused score: {score:.4f} | Research threshold: {PARAMS['threshold']:.2f}")
