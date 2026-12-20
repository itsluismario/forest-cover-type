"""Download a small elevation grid for the Roosevelt National Forest study area.

Run once from the project folder (needs internet, numpy and pillow):
    python download_terrain.py
Writes results/terrain_grid.json, which the 3D map reads offline.
Source: AWS Terrain Tiles (Terrarium encoding), https://registry.opendata.aws/terrain-tiles/
"""
import io, json, math, urllib.request
import numpy as np
from PIL import Image

W, E, S, N = -106.10, -105.30, 40.40, 40.85   # lon/lat box around the four areas
Z = 11                                         # tile zoom (about 60 m per pixel)
COLS = 240                                     # output grid width

def px(lon, lat):
    n = 256 * 2 ** Z
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y

x0, y0 = px(W, N); x1, y1 = px(E, S)
tx0, tx1 = int(x0 // 256), int(x1 // 256)
ty0, ty1 = int(y0 // 256), int(y1 // 256)
big = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256))
for ty in range(ty0, ty1 + 1):
    for tx in range(tx0, tx1 + 1):
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{tx}/{ty}.png"
        print("downloading", url)
        im = np.array(Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=30).read())).convert("RGB"), float)
        big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768

ox, oy = x0 - tx0 * 256, y0 - ty0 * 256
w, h = x1 - x0, y1 - y0
ROWS = max(2, round(COLS * h / w))
xs = (ox + (np.arange(COLS) + 0.5) / COLS * w).astype(int)
ys = (oy + (np.arange(ROWS) + 0.5) / ROWS * h).astype(int)
grid = big[np.ix_(ys, xs)].round().astype(int)
out = {"bbox": [W, S, E, N], "cols": COLS, "rows": ROWS, "min": int(grid.min()), "max": int(grid.max()), "z": grid.ravel().tolist()}
json.dump(out, open("results/terrain_grid.json", "w"), separators=(",", ":"))
print("saved results/terrain_grid.json", COLS, "x", ROWS, "elevation", out["min"], "to", out["max"], "m")
