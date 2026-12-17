"""Screen layout of SPEC section 5 (pure python/numpy/cv2; used by the player and tests).

Coordinates are screen pixels, top-left origin.

* Top band and bottom band are each 0.08*H tall, black. The arm image is letterboxed into the
  area between them, horizontally centred.
* CONTENT box = the image rect widened by 1.08*TILE on each side (clamped to the screen), full
  height. Everything is placed relative to it, NOT to the screen edges, so on a wide screen the
  headset only has to frame the photo (12/3: on the 3440x1440 ultrawide, screen-corner markers
  forced the headset so far back that the arm became small in the camera image).
* ArUco DICT_4X4_50 ids 0,1,2,3 at the top-left, top-right, bottom-right, bottom-left CONTENT
  corners. Each is a white square TILE of side 0.12*H (the white quiet zone is part of the tile:
  the 6x6-cell marker is drawn centred in an 8x8-cell tile, i.e. one cell of quiet zone each side).

Label text: bottom band, between the two bottom markers (text_rect).
16-bit CODE layout (for decoders). Strip inside the TOP band, centred between the two top markers:
    18 cells in a row, each a square of side c = 0.035*H, gap 0.004*H, drawn on a mid-gray (128)
    strip so black cells are distinguishable from the band. Cell centres are at
    x0 + i*(c+gap) + c/2. Cell order left to right:
      cell 0 = black, cell 1 = white      (start guard)
      cells 2..17 = bits of `seq & 0xFFFF`, MSB first, white = 1, black = 0.
    x0 = content centre - 18*(c+gap)/2, y centred in the top band. Use code_cell_centers().
"""
import numpy as np

TOP_BAND = 0.08
BOTTOM_BAND = 0.08
MARKER_TILE = 0.12
CODE_CELL = 0.035
CODE_GAP = 0.004
CODE_BITS = 16
CODE_CELLS = 2 + CODE_BITS
MARKER_IDS = (0, 1, 2, 3)   # TL, TR, BR, BL


def compute_layout(W, H, img_w, img_h):
    band_t, band_b = int(round(TOP_BAND * H)), int(round(BOTTOM_BAND * H))
    avail_h = H - band_t - band_b
    s = min(W / img_w, avail_h / img_h)
    w, h = int(round(img_w * s)), int(round(img_h * s))
    x, y = (W - w) // 2, band_t + (avail_h - h) // 2
    tile = int(round(MARKER_TILE * H))
    pad = int(round(MARKER_TILE * H * 1.08))
    cx0, cx1 = max(0, x - pad), min(W, x + w + pad)
    marker_rects = [(cx0, 0, tile, tile), (cx1 - tile, 0, tile, tile),
                    (cx1 - tile, H - tile, tile, tile), (cx0, H - tile, tile, tile)]
    c = CODE_CELL * H
    pitch = c + CODE_GAP * H
    x0 = (cx0 + cx1) / 2.0 - CODE_CELLS * pitch / 2.0
    yc = band_t / 2.0
    return {"screen_w": W, "screen_h": H, "img_rect": (x, y, w, h), "scale": s,
            "top_band": (0, 0, W, band_t), "bottom_band": (0, H - band_b, W, band_b),
            "content_rect": (cx0, 0, cx1 - cx0, H),
            "marker_rects": marker_rects, "tile": tile,
            "code_x0": x0, "code_yc": yc, "code_cell": c, "code_pitch": pitch,
            "text_rect": (cx0 + pad, H - band_b, (cx1 - pad) - (cx0 + pad), band_b)}


def code_bits(seq):
    """18 cell values (0/1): start guard 0,1 then 16 bits of seq, MSB first."""
    v = int(seq) & 0xFFFF
    return [0, 1] + [(v >> (15 - i)) & 1 for i in range(CODE_BITS)]


def code_cell_centers(lay):
    return [(lay["code_x0"] + i * lay["code_pitch"] + lay["code_cell"] / 2.0, lay["code_yc"])
            for i in range(CODE_CELLS)]


def decode_code(bits):
    """Inverse of code_bits for a list of 18 thresholded cells; None if the guard is wrong."""
    if len(bits) != CODE_CELLS or bits[0] != 0 or bits[1] != 1:
        return None
    v = 0
    for b in bits[2:]:
        v = (v << 1) | int(b)
    return v


def aruco_marker(marker_id, px):
    """6x6-cell DICT_4X4_50 marker image (uint8, px x px)."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.generateImageMarker(d, int(marker_id), int(px))


def marker_tile(marker_id, tile_px):
    """White tile with the marker centred and a one-cell quiet zone (8 cells total)."""
    cell = max(1, tile_px // 8)
    inner = cell * 6
    tile = np.full((tile_px, tile_px), 255, np.uint8)
    off = (tile_px - inner) // 2
    tile[off:off + inner, off:off + inner] = aruco_marker(marker_id, inner)
    return tile


def level_rgb(level):
    return (255, 255, 255) if level else (0, 0, 0)


def label_text(seq, item_id, gt_angle, source, shown):
    gt = "n/a" if gt_angle is None else f"{gt_angle:.1f}"
    return f"#{seq}  {item_id}  GT {gt}°  {source}  shown {shown}"
