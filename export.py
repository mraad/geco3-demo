"""Run GeCo3 on the demo scenes and write data.js next to this file.

Run from a patched GeCo3 clone that holds geco3.pt (see README.md):
PYTHONPATH=. python ../geco3-demo/export.py DIR
DIR holds the images that fetch_naip.py downloads.
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.geometry.polygon import orient

from count_geotiff import detect
from geco import load_model
from inference import instance_color, predict, source_masks

# Whole rasters, counted in tiles: file, prompt, tile and overlap in pixels.
RASTERS = {
    "atlanta": ("Atlanta", "Atlanta.tif", "airplane", 1008, 256),
    "pinal": ("Pinal Airpark", "Pinal.tif", "airplane", 1008, 256),
    "cushing": ("Cushing", "Cushing.tif", "round storage tank", 2016, 512),
}
CLOSEUP = ("Cushing close-up", "CushingCloseup.tif")  # one model run per prompt, without tiles
TANK = [1186, 370, 1300, 482]  # example box in close-up pixels
CLOSEUP_RUNS = [("storage tank", []), ("", [TANK]), ("storage tank", [TANK])]
MIN_SCORE = 0.2  # lowest value of the page's threshold slider
MAX_SIDE = 2048  # largest image the ArcGIS SDK draws safely on every device


def data_url(image, format, **options):
    buffer = io.BytesIO()
    image.save(buffer, format, **options)
    return f"data:image/{format.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def mask_url(mask, color):
    # Palette PNG: index 0 is transparent, index 1 is the instance colour.
    image = mask.convert("P", dither=Image.Dither.NONE).point(lambda v: 1 if v else 0)
    image.putpalette([0, 0, 0, *map(int, color)])
    return data_url(image, "PNG", transparency=0, optimize=True)


def scene(name, image, extent):
    tiles = []
    for y in range(0, image.height, MAX_SIDE):
        for x in range(0, image.width, MAX_SIDE):
            box = [x, y, min(x + MAX_SIDE, image.width), min(y + MAX_SIDE, image.height)]
            tiles.append({"box": box, "src": data_url(image.crop(box), "WEBP", quality=60)})
    return {"name": name, "width": image.width, "height": image.height, "extent": extent, "tiles": tiles}


def drop_nested(boxes, scores, masks):
    """Keep the best-scoring box of each nested group (70% of the smaller box covered)."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept = []
    for i, box in enumerate(boxes):  # sorted by score
        size = (torch.minimum(box[2:], boxes[kept, 2:]) - torch.maximum(box[:2], boxes[kept, :2])).clamp(min=0)
        if (size.prod(1) < 0.7 * torch.minimum(area[i], area[kept])).all():
            kept.append(i)
    return boxes[kept], scores[kept], [masks[i] for i in kept]


def outline(mask):
    """Rings of a mask in raster pixels, clockwise on a north-up map; specks under 10 pixels are dropped."""
    (x, y), crop = mask
    crop = np.asarray(crop).astype("uint8")
    parts = [shape(s) for s, _ in shapes(crop, crop > 0, transform=rasterio.Affine.translation(x, y))]
    parts = [orient(p.simplify(1)) for p in parts if p.area >= 10]
    return [[[round(v, 1) for v in point] for point in ring.coords] for p in parts for ring in (p.exterior, *p.interiors)]


def detection(box, score):
    return {"box": [round(v, 1) for v in box.tolist()], "score": round(float(score), 4)}


def read(path):
    with rasterio.open(Path(sys.argv[1]) / path) as src:
        return Image.fromarray(src.read([1, 2, 3]).transpose(1, 2, 0)), list(src.bounds)


def main():
    model = load_model("geco3.pt", "cuda" if torch.cuda.is_available() else "cpu")
    scenes, runs = {}, []
    for key, (name, path, text, tile, overlap) in RASTERS.items():
        scenes[key] = scene(name, *read(path))
        with rasterio.open(Path(sys.argv[1]) / path) as src:
            found = drop_nested(*detect(model, src, text, MIN_SCORE, tile, overlap, max_masks=1000))
        detections = [{**detection(box, score), "rings": outline(mask) if mask else []} for box, score, mask in zip(*found)]
        runs.append({"scene": key, "text": text, "exemplars": [], "detections": detections})

    image, extent = read(CLOSEUP[1])
    scenes["closeup"] = scene(CLOSEUP[0], image, extent)
    for text, exemplars in CLOSEUP_RUNS:
        result = predict(model, image, text, exemplars)
        keep = result["scores"] >= MIN_SCORE  # sorted by score, so this is a prefix
        logits = torch.from_numpy(result["mask_logits"][: keep.sum()])
        masks = source_masks(logits, result["ids"][: len(logits)], *image.size)
        detections = []
        for box, score, i in zip(result["boxes"][keep], result["scores"][keep], result["ids"][keep]):
            item = detection(box, score)
            if i in masks:
                bounds, mask = masks[i]
                item["mask"] = {"box": bounds, "src": mask_url(mask, instance_color(i))}
            detections.append(item)
        runs.append({"scene": "closeup", "text": text, "exemplars": exemplars, "detections": detections})
    for run in runs:
        scores = [d["score"] for d in run["detections"]]
        print(run["scene"], repr(run["text"]), len(run["exemplars"]), {t: sum(s >= t for s in scores) for t in (0.2, 0.3, 0.4, 0.5)})
    with open(Path(__file__).with_name("data.js"), "w") as f:
        f.write(f"const SCENES = {json.dumps(scenes)};\nconst RUNS = {json.dumps(runs)};\n")


if __name__ == "__main__":
    main()
