"""Build the data file for the web map: detections vs OpenStreetMap, and the vehicle path per stretch.

    python tools/loop_map/web_map_data.py <loop dir> <out json>

The georeferencing anchored each stretch at intersection nodes, which lie on the street centreline, so
the reconstructed path runs along the centreline. For display, the path is smoothed (moving average
over ~5 positions) and shifted LANE_OFFSET_M to the right of the direction of travel, where the car
actually drove (right-hand traffic).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

LANE_OFFSET_M = 3.0
LAT0 = 41.87678
M_LAT, M_LON = 111_132.0, 111_320.0 * math.cos(math.radians(LAT0))
NAMES = {'A': 'Plymouth Ct, northbound', 'B': 'State St, southbound'}


def to_xy(lonlat, origin):
    return np.c_[(lonlat[:, 0] - origin[0]) * M_LON, (lonlat[:, 1] - origin[1]) * M_LAT]


def to_lonlat(xy, origin):
    return np.c_[origin[0] + xy[:, 0] / M_LON, origin[1] + xy[:, 1] / M_LAT]


def lane_path(lonlat):
    origin = lonlat[0]
    xy = to_xy(lonlat, origin)
    k = 5  # moving average, ends kept
    pad = np.pad(xy, ((k // 2, k // 2), (0, 0)), mode='edge')
    smooth = np.stack([np.convolve(pad[:, i], np.ones(k) / k, mode='valid') for i in range(2)], 1)
    smooth[0], smooth[-1] = xy[0], xy[-1]
    heading = np.gradient(smooth, axis=0)
    heading /= np.linalg.norm(heading, axis=1, keepdims=True) + 1e-9
    right = np.c_[heading[:, 1], -heading[:, 0]]  # x = east, y = north
    shifted = smooth + LANE_OFFSET_M * right
    bearing = np.degrees(np.arctan2(heading[:, 0], heading[:, 1]))  # clockwise from north
    length = float(np.linalg.norm(np.diff(shifted, axis=0), axis=1).sum())
    return to_lonlat(shifted, origin), bearing, length


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = json.loads((root / 'compare.json').read_text())
    geo = json.loads((root / 'objects.geojson').read_text())
    paths = [np.array(f['geometry']['coordinates']) for f in geo['features'] if f['geometry']['type'] == 'LineString']
    stretches = []
    for key, p in zip('AB', paths):
        lonlat, bearing, length = lane_path(p)
        stretches.append({'name': NAMES[key], 'length_m': round(length),
                          'path': [[round(la, 7), round(lo, 7)] for lo, la in lonlat],
                          'bearing': [round(float(b), 1) for b in bearing]})
    points = [{k: r.get(k) for k in ('class', 'status', 'lat', 'lon', 'osm', 'offset_m', 'frames_seen')} for r in rows]
    counts = {s: sum(r['status'] == s for r in rows) for s in ('agree', 'osm_only', 'detected_only', 'not_in_view')}
    out.write_text(json.dumps({'stretches': stretches, 'points': points, 'counts': counts}))
    print(out, counts, [s['length_m'] for s in stretches])


if __name__ == '__main__':
    main()
