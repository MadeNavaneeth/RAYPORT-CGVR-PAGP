"""Build an offline, shareable RayPort results page from the recorded experiment.

Run the CUDA demo first to create the two PNG previews, then run this script.
"""
import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261201T035738Z"
DEMO_VOLUME_SHA256 = "864a36166e66bd1becf5971a7b57b3e7dcdd132b36ad07c21a9310aec4527dd1"


def main():
    volume = ROOT / "data" / "vol" / "s128_f015.vol"
    if not volume.is_file() or hashlib.sha256(volume.read_bytes()).hexdigest() != DEMO_VOLUME_SHA256:
        raise ValueError("The demo volume does not match the recorded 15% input. Regenerate it with --n 128 --kind spheres --fill 0.15 --seed 1.")
    rows = list(csv.DictReader((ROOT / "experiments" / RUN_ID / "results.csv").open(encoding="utf-8")))
    data = {}
    for fill, filename in ((5, "s128_f005.vol"), (15, "s128_f015.vol"), (60, "s128_f060.vol")):
        data[str(fill)] = {}
        for backend in ("cuda", "openacc"):
            data[str(fill)][backend] = {}
            for mode in ("dense", "brick"):
                found = [r for r in rows if r["volume"].endswith(filename) and r["backend"] == backend and r["ess"] == mode]
                if len(found) != 1 or found[0]["status"] != "ok" or found[0]["lookups_match"] != "1":
                    raise ValueError(f"Missing or invalid result: {fill}% {backend} {mode}")
                r = found[0]
                data[str(fill)][backend][mode] = {"ms": float(r["ms_median"]), "lookups": int(r["lookups"])}
    images = {}
    for mode in ("dense", "brick"):
        image = ROOT / "out" / f"demo_live_{mode}.png"
        if not image.is_file():
            raise FileNotFoundError(f"Run tools/demo_live.ps1 to generate {image}")
        images[mode] = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    template = (ROOT / "tools" / "results_template.html").read_text(encoding="utf-8")
    result = template.replace("__DENSE_IMAGE__", images["dense"]).replace("__BRICK_IMAGE__", images["brick"])
    result = result.replace("__RESULT_DATA__", json.dumps(data, separators=(",", ":")))
    output = ROOT / "docs" / "results" / "RayPort_Results.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result, encoding="utf-8")
    print(f"Created {output} from {RUN_ID}")


if __name__ == "__main__":
    main()
