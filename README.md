# GeCo3 on aerial images

[GeCo3](https://github.com/jerpelhan/GECO3) counts and outlines objects in an image from a text prompt, an example box, or both. This report runs it on public domain aerial images of two airports and an oil storage terminal.

**[Open the interactive map](https://mraad.github.io/geco3-demo/)**: pan, zoom, change the score threshold, and turn boxes and masks on or off. It shows saved results. To run the model on your own image, use the [author's demo on Hugging Face](https://huggingface.co/spaces/jerpelhan/GECO3).

[Why did GeCo3 count parked cars as airplanes?](https://thunderheadxpler.blogspot.com/2026/12/counting-airplanes-with-geco3-why-tile.html) I changed the tile size over Atlanta and checked where the extra detections landed.

![Airplanes that GeCo3 outlined at Pinal Airpark](pinal.jpg)

## Thanks

Special thanks to **Jer Pelhan**, the original author of GeCo3, who provided the model weights and gave permission to use them for non-commercial research. The model is the author's work; this repository only applies it. The original repository is [jerpelhan/GECO3](https://github.com/jerpelhan/GECO3).

**The weights are not in this repository and must not be requested here.** The [GeCo3 README](https://github.com/jerpelhan/GECO3#demo-installation) explains how to ask the author for them.

This work was done for non-commercial research and development only.

## Results

Counts at the default score threshold of 0.30:

| Scene | Prompt | Tile / overlap | Count |
| --- | --- | --- | --- |
| Atlanta airport, Georgia | "airplane" | 1008 / 256 px | 79 |
| Pinal Airpark, Arizona | "airplane" | 1008 / 256 px | 150 |
| Cushing oil terminal, Oklahoma | "round storage tank" | 2016 / 512 px | 66 |
| Cushing close-up | "storage tank" | whole image | 16 |
| Cushing close-up | one example box | whole image | 16 |
| Cushing close-up | "storage tank" and one example box | whole image | 16 |

These images have no ground-truth labels. The results were checked by eye, so the counts are not accuracy figures. Known weak spot: a scrapyard at the top of the Pinal image, where parts of broken-up aircraft may be miscounted.

Large images are counted in overlapping full-resolution tiles. Boxes cut by an inner tile edge are dropped, because the overlap holds them whole in the next tile, and duplicates are removed by non-maximum suppression (IoU 0.5). A box nested in a better-scoring one is also dropped. Tile size matters: larger tiles give more context, smaller tiles show small objects larger.

## Hardware and configuration

| Item | Used here |
| --- | --- |
| Machine | NVIDIA DGX Spark |
| Chip | NVIDIA GB10 (arm64 CPU and Blackwell GPU, 128 GB unified memory) |
| System | DGX OS 7 on Ubuntu 24.04, NVIDIA driver 620.73.04 |
| Python | 3.12.15 |
| PyTorch | 2.9.1+cu130, torchvision 0.24.1, CUDA 13.0 |
| Other packages | numpy 2.5.5, pillow 12.3.0, timm 1.0.28, ftfy 6.3.1, regex 2026.12.32, iopath 0.1.10, rasterio 1.5.2, shapely 2.2.0 |
| GeCo3 | commit `64c92df14addc3418d8c406949ccf60937b1f347` with `geco3.patch` |
| Model input | 1008 x 1008 px per tile |
| Peak GPU memory | 3.9 GB allocated by PyTorch |
| Time | about 0.5 s per tile (median); 25 s for all scenes, including loading the model and writing the page data |

PyTorch 2.7.1+cu128 failed on this machine. The PyTorch warning about CUDA capability 12.1 is harmless.

`geco3.patch` changes two things in GeCo3: weights are memory-mapped only on the CPU, because copying mapped weights to this GPU took minutes, and the number of masks per image can be set.

## Replicate it

You need the weights from the author, saved as `geco3.pt`. On a DGX Spark:

```bash
git clone https://github.com/mraad/geco3-demo
git clone https://github.com/jerpelhan/GECO3
cd GECO3
git checkout 64c92df14addc3418d8c406949ccf60937b1f347
git apply ../geco3-demo/geco3.patch
# copy geco3.pt into this folder

uv venv --python 3.12
uv pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install numpy==2.5.5 pillow==12.3.0 timm==1.0.28 ftfy==6.3.1 regex==2026.12.32 iopath==0.1.10 rasterio==1.5.2 shapely==2.2.0
```

On another NVIDIA GPU, use the PyTorch build that suits it; see the GeCo3 README. Without a GPU the script runs on the CPU, much more slowly.

Fetch the images one at a time, because the USGS service times out under load:

```bash
mkdir ../images
fetch() { .venv/bin/python ../geco3-demo/fetch_naip.py "../images/$1.tif" "${@:2}"; }
fetch Atlanta         -84.4277  33.6407 3000 2250 0.6
fetch Pinal          -111.3260  32.5100 3000 2250 0.6
fetch Cushing         -96.7574  35.9450 3000 2250 0.6
fetch CushingCloseup  -96.7596  35.9482 1600 1200 0.4
```

Run the model, then open `geco3-demo/index.html`:

```bash
export PYTHONPATH=.
.venv/bin/python ../geco3-demo/test_count_geotiff.py
.venv/bin/python ../geco3-demo/export.py ../images
```

To count in your own GeoTIFF: `.venv/bin/python ../geco3-demo/count_geotiff.py IMAGE.tif OUT.geojson --text "airplane"`. The overlap must exceed the largest object in pixels.

USGS updates its imagery, so later downloads can give different counts.

## Credits and licence

- **Model:** GeCo3 by Jer Pelhan, an extension of [GeCo2](https://arxiv.org/abs/2511.08048) based on Meta's [SAM 3](https://arxiv.org/abs/2511.16719). Please cite both papers in publications.
- **Images:** USDA National Agriculture Imagery Program, courtesy of the U.S. Geological Survey, [The National Map](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer). Public domain.
- **Map:** [ArcGIS Maps SDK for JavaScript](https://developers.arcgis.com/javascript/latest/), loaded from Esri. The satellite basemap belongs to Esri and its suppliers and is not stored here.
- **Terms:** non-commercial research and education only, under the [GeCo3 licence](LICENSE) and the [SAM License](SAM_LICENSE.txt). This is not an official GeCo3 repository.
