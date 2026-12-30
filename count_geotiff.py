"""Count objects in a large GeoTIFF: GeCo3 on overlapping full-resolution tiles, saved as GeoJSON."""

import argparse
import json

import rasterio
import torch
from PIL import Image
from rasterio.warp import transform_geom
from rasterio.windows import Window
from torchvision.ops import nms

from geco import load_model
from inference import MAX_MASKS, predict, source_masks


def starts(size, tile, overlap):
    """Tile offsets that cover `size`; the last tile is flush with the edge."""
    last = max(size - tile, 0)
    return [*range(0, last, tile - overlap), last]


def uncut(boxes, x, y, tile_w, tile_h, width, height, margin=2):
    """Drop boxes cut by an inner tile edge: the overlap holds them whole in the next tile."""
    return (
        ((boxes[:, 0] > margin) | (x == 0))
        & ((boxes[:, 1] > margin) | (y == 0))
        & ((boxes[:, 2] < tile_w - margin) | (x + tile_w == width))
        & ((boxes[:, 3] < tile_h - margin) | (y + tile_h == height))
    )


def detect(model, src, text, threshold=0.3, tile=1008, overlap=256, max_masks=MAX_MASKS):
    """Boxes (xyxy, raster pixels), scores and masks for a whole raster, best score first.

    A mask is ((x, y) of its top left raster pixel, cropped image), or None if it is empty or
    past the `max_masks` best detections of its tile.
    """
    all_boxes, all_scores, all_masks = [torch.empty(0, 4)], [torch.empty(0)], []
    for y in starts(src.height, tile, overlap):
        for x in starts(src.width, tile, overlap):
            w, h = min(tile, src.width), min(tile, src.height)
            pixels = src.read([1, 2, 3], window=Window(x, y, w, h))
            result = predict(model, Image.fromarray(pixels.transpose(1, 2, 0)), text, max_masks=max_masks)
            boxes, scores = torch.from_numpy(result["boxes"]), torch.from_numpy(result["scores"])
            keep = (scores >= threshold) & uncut(boxes, x, y, w, h, src.width, src.height)
            all_boxes.append(boxes[keep] + torch.tensor([x, y, x, y]))
            all_scores.append(scores[keep])
            ids, logits = result["ids"], torch.from_numpy(result["mask_logits"])
            masked = keep[: len(logits)]
            crops = source_masks(logits[masked], ids[: len(logits)][masked.numpy()], w, h)
            for i in ids[keep.numpy()]:
                bounds, crop = crops.get(i, (None, None))
                all_masks.append(((x + bounds[0], y + bounds[1]), crop) if bounds else None)
    boxes, scores = torch.cat(all_boxes), torch.cat(all_scores)
    kept = nms(boxes, scores, 0.5)
    return boxes[kept], scores[kept], [all_masks[i] for i in kept]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("output")
    parser.add_argument("--text", required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--tile", type=int, default=1008)
    parser.add_argument("--overlap", type=int, default=256, help="must exceed the largest object, in pixels")
    parser.add_argument("--weights", default="geco3.pt")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.tile:
        parser.error("--overlap must be at least 0 and smaller than --tile")

    model = load_model(args.weights, "cuda" if torch.cuda.is_available() else "cpu")
    with rasterio.open(args.image) as src:
        boxes, scores, _ = detect(model, src, args.text, args.threshold, args.tile, args.overlap, max_masks=0)
        features = []
        for (x1, y1, x2, y2), score in zip(boxes.tolist(), scores.tolist()):
            ring = [src.transform @ p for p in ((x1, y1), (x1, y2), (x2, y2), (x2, y1), (x1, y1))]
            geometry = transform_geom(src.crs, "EPSG:4326", {"type": "Polygon", "coordinates": [ring]})
            features.append({"type": "Feature", "geometry": geometry, "properties": {"score": score}})
    with open(args.output, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    print("Count:", len(features))


if __name__ == "__main__":
    main()
