# Sentinel-2 Burned-Area Delineation

Unsupervised burned-area delineation from multispectral Sentinel-2 imagery using spectral masking, Yen thresholding on the Normalized Burn Ratio (NBR), and distance-transform-seeded flood-fill region growing.

Evaluated across 32 European wildfires from the Satellite Burned Area (Copernicus Emergency Management Service) dataset, achieving **91% mean accuracy**, **77% mean recall**, and **73% mean precision** with no training labels. Presented as a poster at **GeoResolution 2024**.

![Madeira wildfire burned-area delineation pipeline](assets/madeira_panels.jpg)

## Pipeline

1. **Spectral pre-masking** (`Preliminary_Burned_Area`)
   - Computes **NDVI** (bands 8 & 4), **NDWI** (bands 3 & 8), and **NDSI** (bands 3 & 11) to mask out unburned vegetation, water, and snow/cloud pixels prior to burn detection.
2. **Burn ratio & automatic thresholding**
   - Computes the **Normalized Burn Ratio** (NBR, bands 8 & 12) on pre- and post-fire scenes and applies **Yen thresholding** (`skimage.filters.threshold_yen`) to the unmasked post-fire NBR to isolate high-confidence burned pixels.
3. **Seeded region growing** (`Region_Growing`)
   - Applies a Chebyshev distance transform (`cv2.DIST_C`) to the initial NBR mask to suppress spurious detections, selects local maxima above 20% of the peak distance as seed points, and grows each region over the normalized NBR surface using tolerance-bounded flood fill (`skimage.segmentation.flood`) to recover lower-severity burn boundaries.

## Usage

```bash
pip install -r requirements.txt
python burned_area.py
```

### Expected data layout

Pre- and post-fire Sentinel-2 GeoTIFF scenes and Copernicus EMS ground-truth masks are not redistributed in this repository. Place each fire folder under `data/`:

```text
data/
  <fire_folder>/
    sentinel2_<pre_fire_date>.tiff
    sentinel2_<post_fire_date>.tiff
    <fire_folder>_mask.png
```

Per-fire diagnostic figures and final burn masks are written to `outputs/<fire_name>_output/`.
