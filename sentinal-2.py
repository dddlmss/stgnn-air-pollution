from pathlib import Path
from datetime import date
import pandas as pd

from sentinelhub import (
    SHConfig,
    BBox,
    CRS,
    DataCollection,
    MimeType,
    SentinelHubCatalog,
    SentinelHubRequest,
    bbox_to_dimensions,
)

PROJECT_ROOT = Path.cwd()
OUT_DIR = PROJECT_ROOT / "sentinel"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE = date.today().isoformat()

SEOUL_BBOX = [126.764, 37.428, 127.183, 37.701]
MAX_CLOUD = 20
RESOLUTION = 20
MAX_DOWNLOADS = 3

config = SHConfig()
config.sh_client_id = "sh-56f4b7b1-ff6f-49cc-8778-3ee69cb0349c"
config.sh_client_secret = "Cb01hYcbfKvl4Xvo0OkIZSmRuEBB4LVW"
config.sh_base_url = "https://sh.dataspace.copernicus.eu"
config.sh_token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"

bbox = BBox(bbox=SEOUL_BBOX, crs=CRS.WGS84)

# Explicitly bind the collection to the CDSE service URL
s2_l1c_cdse = DataCollection.SENTINEL2_L1C.define_from(
    "s2l1c-cdse",
    service_url=config.sh_base_url
)

catalog = SentinelHubCatalog(config=config)

search_iterator = catalog.search(
    s2_l1c_cdse,
    bbox=bbox,
    time=(START_DATE, END_DATE),
    filter=f"eo:cloud_cover < {MAX_CLOUD}",
    fields={
        "include": [
            "id",
            "properties.datetime",
            "properties.eo:cloud_cover",
            "properties.s2:mean_solar_azimuth",
            "properties.s2:mean_solar_zenith",
            "properties.view:sun_azimuth",
            "properties.view:sun_elevation",
            "assets",
        ],
        "exclude": [],
    },
)

items = list(search_iterator)
print(f"Found {len(items)} Sentinel-2 L1C items intersecting Seoul bbox.")

rows = []
for item in items:
    props = item["properties"]
    rows.append(
        {
            "id": item["id"],
            "datetime": props.get("datetime"),
            "eo_cloud_cover": props.get("eo:cloud_cover"),
            "s2_mean_solar_azimuth": props.get("s2:mean_solar_azimuth"),
            "s2_mean_solar_zenith": props.get("s2:mean_solar_zenith"),
            "view_sun_azimuth": props.get("view:sun_azimuth"),
            "view_sun_elevation": props.get("view:sun_elevation"),
        }
    )

meta_df = pd.DataFrame(rows).sort_values("datetime").reset_index(drop=True)
meta_csv = OUT_DIR / "sentinel2_l1c_seoul_metadata.csv"
meta_df.to_csv(meta_csv, index=False, encoding="utf-8-sig")
print(f"Saved metadata CSV: {meta_csv}")

meta_df["date"] = pd.to_datetime(meta_df["datetime"]).dt.strftime("%Y-%m-%d")
unique_dates = meta_df["date"].dropna().unique().tolist()

if MAX_DOWNLOADS is not None:
    unique_dates = unique_dates[:MAX_DOWNLOADS]

print(f"Will download {len(unique_dates)} date(s).")

size = bbox_to_dimensions(bbox, resolution=RESOLUTION)
print(f"Output size at {RESOLUTION} m: {size}")

evalscript = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: [
        "B02", "B03", "B04", "B05", "B06", "B07",
        "sunAzimuthAngles", "sunZenithAngles",
        "viewAzimuthMean", "viewZenithMean",
        "dataMask"
      ]
    }],
    output: {
      bands: 11,
      sampleType: "FLOAT32"
    },
    mosaicking: "SIMPLE"
  };
}

function evaluatePixel(sample) {
  return [
    sample.B02,
    sample.B03,
    sample.B04,
    sample.B05,
    sample.B06,
    sample.B07,
    sample.sunAzimuthAngles,
    sample.sunZenithAngles,
    sample.viewAzimuthMean,
    sample.viewZenithMean,
    sample.dataMask
  ];
}
"""

for d in unique_dates:
    print(f"Downloading {d} ...")

    request = SentinelHubRequest(
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=s2_l1c_cdse,
                time_interval=(d, d),
                other_args={
                    "dataFilter": {
                        "maxCloudCoverage": MAX_CLOUD,
                        "mosaickingOrder": "mostRecent"
                    }
                },
            )
        ],
        responses=[
            SentinelHubRequest.output_response("default", MimeType.TIFF)
        ],
        bbox=bbox,
        size=size,
        config=config,
        data_folder=str(OUT_DIR),
    )

    data = request.get_data(save_data=True)
    print("Saved request output under:", request.get_filename_list())