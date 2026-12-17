# From phone video to map objects

The pipeline behind report section 7: segment a drive, reconstruct it in 3D with VGGT, place the
detected poles, signs and lights on the map, and compare them with OpenStreetMap.

```mermaid
flowchart LR
  V[video frames] --> S[segment.py / seg_video.py]
  V --> G[vggt_run.py]
  S --> B[map_build.py]
  G --> B
  B --> M[map_segments.py]
  M --> L[lift_save.py]
  L --> F[map_final.py]
  F --> O[osm_compare.py]
  O --> W[web_map_data.py]
```

| Script | Role |
|---|---|
| `segment.py` | Class maps (0–4) for the 3 fps frames used in reconstruction |
| `seg_video.py` | Overlay frames for the full 30 fps detection video |
| `vggt_run.py` | VGGT-1B in overlapping chunks: cameras, depth, confidence |
| `map_build.py` | Shared geometry: crop, ground plane, occluder mask, pixel → 3D |
| `map_georef.py` | OpenStreetMap loading, projection, street matching (library used by the stages below) |
| `map_segments.py` | Per stretch: one VGGT run, anchored to two OSM intersections for scale, heading and position |
| `lift_save.py` | Lifts segmented pixels into map coordinates once, for fast iteration |
| `map_final.py` | Clusters points into objects; writes GeoJSON and a report |
| `osm_compare.py` | Matches objects with OSM: agree, missed, candidate additions, not in view |
| `web_map_data.py` | The data file for the interactive map in the web demo |
| `render3d.py`, `compose.py` | The 3D fly-through and the side-by-side video |

Each script's docstring gives its exact command line.
