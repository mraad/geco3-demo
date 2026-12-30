"""Fetch a USGS NAIP orthoimage as an EPSG:3857 GeoTIFF. Needs rasterio.

python fetch_naip.py OUT.tif LON LAT WIDTH HEIGHT METRES_PER_PIXEL
"""

import math
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window

URL = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage?"
BLOCK = 750  # the service times out on large requests
TRIES = 6


def fetch(url):
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(url, timeout=30) as response, MemoryFile(response.read()) as f, f.open() as src:
                return src.read([1, 2, 3])
        except (OSError, rasterio.errors.RasterioError):
            if attempt == TRIES - 1:
                raise
            time.sleep(5 * (attempt + 1))


def main(out, lon, lat, width, height, metres):
    width, height = int(width), int(height)
    lat = math.radians(float(lat))
    size = float(metres) / math.cos(lat)  # Web Mercator units per pixel
    left = math.radians(float(lon)) * 6378137 - width / 2 * size
    top = math.log(math.tan(math.pi / 4 + lat / 2)) * 6378137 + height / 2 * size

    windows = [Window(x, y, min(BLOCK, width - x), min(BLOCK, height - y))
               for y in range(0, height, BLOCK) for x in range(0, width, BLOCK)]
    urls = []
    for w in windows:
        x, y = left + w.col_off * size, top - w.row_off * size
        urls.append(URL + urllib.parse.urlencode({
            "bbox": f"{x},{y - w.height * size},{x + w.width * size},{y}", "bboxSR": 3857, "imageSR": 3857,
            "size": f"{w.width},{w.height}", "bandIds": "0,1,2", "format": "tiff", "f": "image"}))
    with ThreadPoolExecutor(4) as pool:
        blocks = list(pool.map(fetch, urls))
    with rasterio.open(out, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=from_origin(left, top, size, size), compress="deflate") as dst:
        for window, block in zip(windows, blocks):
            dst.write(block, window=window)


if __name__ == "__main__":
    main(*sys.argv[1:])
