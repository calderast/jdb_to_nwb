"""
Interactive tool to get hex centroids from a hex maze video by drawing circles on barrier cylinders.

Instead of clicking the center of each of the 49 hexes, the user draws circles (3 points on the rim)
on a few barrier cylinders (usually the permanent barriers, but any visible cylinder works).
Each cylinder is the inscribed circle of its hex, so its center sits on the ideal hex lattice.
We fit a perspective transform (homography) from the ideal hex lattice to the video frame
using the drawn circles, then project all 49 hex centroids into video pixel coordinates.

Two output modes:
- Follow circles (default for new sessions): the fit is smoothly warped so it passes exactly through every
  drawn circle center, so centroids follow local deviations of the real maze (like clicking centroids by hand).
- Perfect fit: centroids come from the fitted perspective transform only (a perfectly regular maze).
A saved session keeps the mode it was saved with.

The output csv has columns hex, x, y (49 rows), the same format used by add_hex_centroids in convert_video.py.

Usage (e.g. from a jupyter notebook):
    from jdb_to_nwb.hex_centroid_tool import HexCentroidApp
    app = HexCentroidApp(video_file_path, output_dir, view_angle=1)
    centroids = app.run()  # opens a window, returns {hex: (x, y)} when the window is closed
"""

import csv
import ctypes
import itertools
import json
import math
import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib import patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.interpolate import RBFInterpolator
from hexmaze.plotting import get_hex_centroids

NUM_HEXES = 49
REWARD_PORT_HEXES = (1, 2, 3)

# The ideal lattice uses hexmaze's scale=1 (hex width = 1, side length = 0.5)
HEX_SIDE = 0.5
NEIGHBOR_DISTANCE = math.sqrt(3) / 2
# Barrier cylinders are the inscribed circles of the hexes
RIM_RADIUS = NEIGHBOR_DISTANCE / 2
# Offsets from a hex centroid to its 6 neighbors (flat-top hexes, as in hexmaze)
NEIGHBOR_VECTORS = [(0, NEIGHBOR_DISTANCE), (0, -NEIGHBOR_DISTANCE),
                    (0.75, NEIGHBOR_DISTANCE / 2), (0.75, -NEIGHBOR_DISTANCE / 2),
                    (-0.75, NEIGHBOR_DISTANCE / 2), (-0.75, -NEIGHBOR_DISTANCE / 2)]
# Vertices of a flat-top hex and points on its inscribed circle, relative to the hex center
HEX_VERTEX_OFFSETS = HEX_SIDE * np.column_stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)])
_RIM_ANGLES = np.linspace(0, 2 * np.pi, 49)
RIM_OFFSETS = RIM_RADIUS * np.column_stack([np.cos(_RIM_ANGLES), np.sin(_RIM_ANGLES)])

# Circles further than this (px) from where the perfect fit puts them are shown in red in the list
LARGE_ERROR_PX = 3.0


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------

def circle_from_3_points(p1, p2, p3) -> tuple[float, float, float]:
    """
    Return the circle (center_x, center_y, radius) passing through 3 points.
    Raises ValueError if the points are (nearly) collinear.
    """
    (x1, y1), (x2, y2), (x3, y3) = p1, p2, p3
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-6:
        raise ValueError("The 3 points are (nearly) collinear, so they do not define a circle")
    s1, s2, s3 = x1**2 + y1**2, x2**2 + y2**2, x3**2 + y3**2
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return cx, cy, math.hypot(x1 - cx, y1 - cy)


def _get_lattice_gaps(hex_positions: dict) -> dict[tuple, frozenset]:
    """
    Find lattice positions next to the open hexes that are not open hexes themselves.
    Returns a dict of (x, y) position: frozenset of neighboring open hexes.
    """
    open_points = np.array(list(hex_positions.values()))
    gaps = {}
    for hex_id, (x, y) in hex_positions.items():
        for dx, dy in NEIGHBOR_VECTORS:
            pos = (round(x + dx, 6), round(y + dy, 6))
            if np.min(np.hypot(open_points[:, 0] - pos[0], open_points[:, 1] - pos[1])) > 0.1:
                gaps.setdefault(pos, set()).add(hex_id)
    return {pos: frozenset(hexes) for pos, hexes in gaps.items()}


def _get_permanent_barrier_names() -> dict[frozenset, str]:
    """
    Name the permanent barriers P1, P2, ... (top to bottom, left to right with hex 1 on top).
    Each barrier is identified by the set of open hexes around it, so names stay the same for all view angles.

    Permanent barriers are the lattice gaps inside the maze (surrounded by 6 open hexes)
    and on the maze edges (3 open hexes), except the edge spots next to the reward ports,
    which are open half-hexes (same as hexmaze's plotting of permanent barriers).
    """
    gaps = _get_lattice_gaps(get_hex_centroids(view_angle=1, scale=1))
    barriers = [(pos, hexes) for pos, hexes in gaps.items()
                if len(hexes) == 6 or (len(hexes) == 3 and not hexes & set(REWARD_PORT_HEXES))]
    barriers.sort(key=lambda item: (-item[0][1], item[0][0]))
    return {hexes: f"P{i + 1}" for i, (_, hexes) in enumerate(barriers)}


def get_lattice_positions(view_angle: int = 1) -> dict:
    """
    Return the ideal (x, y) position of all 49 hexes (int keys) and all permanent barriers
    ("P1", "P2", ... keys) for this view angle. Coordinates have y pointing up with the
    view_angle port on top, matching how the maze looks in the video.
    """
    hex_positions = get_hex_centroids(view_angle=view_angle, scale=1)
    barrier_names = _get_permanent_barrier_names()
    positions = dict(hex_positions)
    for pos, hexes in _get_lattice_gaps(hex_positions).items():
        if hexes in barrier_names:
            positions[barrier_names[hexes]] = pos
    return positions


def get_permanent_barrier_keys(lattice: dict) -> list[str]:
    """Return permanent barrier keys in the suggested drawing order (top to bottom, left to right)."""
    keys = [key for key in lattice if isinstance(key, str)]
    return sorted(keys, key=lambda key: (round(-lattice[key][1], 6), lattice[key][0]))


def _has_collinear_triple(points) -> bool:
    """True if any 3 of the points lie on one line (twice the triangle area is ~0)."""
    return any(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-9
               for a, b, c in itertools.combinations(points, 3))


def fit_lattice_transform(ideal_points, image_points):
    """
    Fit a 3x3 transform mapping ideal lattice points to image points.

    Uses a least-squares homography (perspective) when the points allow it: 5+ points,
    or exactly 4 points with no 3 on a line. Otherwise falls back to a least-squares
    affine transform (3+ points not all on a line).
    Returns None if there are too few points or the fit fails.
    """
    src = np.asarray(ideal_points, dtype=float)
    dst = np.asarray(image_points, dtype=float)
    if len(src) < 3:
        return None
    if len(src) >= 5 or (len(src) == 4 and not _has_collinear_triple(src)):
        H, _ = cv2.findHomography(src, dst, 0)
    else:
        A = np.hstack([src, np.ones((len(src), 1))])
        if np.linalg.matrix_rank(A) < 3:
            return None
        M, *_ = np.linalg.lstsq(A, dst, rcond=None)  # [x y 1] @ M = [u v]
        H = np.vstack([M.T, [0, 0, 1]])
    if H is None or not np.all(np.isfinite(H)):
        return None
    return H


def is_affine(H) -> bool:
    return np.allclose(H[2, :2], 0)


def fit_lattice_transform_from_rims(ideal_points, rim_point_sets, iterations: int = 5):
    """
    Fit the lattice transform from 3 clicked rim points per cylinder.

    Under perspective a rim circle appears as an ellipse, so the center of the circle through
    3 clicked image points is slightly off from the true projected rim center (a few px for a tilted camera).
    We fix this iteratively: map the rim points back to the ideal plane with the current fit,
    fit the circle there (exact, the rim really is a circle in that plane), map its center back into
    the image, and refit.

    Returns (H, image_centers) where image_centers are the corrected rim centers, or (None, None).
    """
    centers = np.array([circle_from_3_points(*points)[:2] for points in rim_point_sets])
    H = fit_lattice_transform(ideal_points, centers)
    for _ in range(iterations if H is not None else 0):
        H_inv = np.linalg.inv(H)
        try:
            ideal_centers = [circle_from_3_points(*project_points(H_inv, points))[:2] for points in rim_point_sets]
        except ValueError:
            break
        new_H = fit_lattice_transform(ideal_points, project_points(H, ideal_centers))
        if new_H is None:
            break
        H, centers = new_H, project_points(H, ideal_centers)
    return H, centers


def fit_residual_warp(H, ideal_points, image_points):
    """
    Smooth correction on top of the lattice transform H, so that the mapping passes exactly through
    every drawn circle center ("follow circles" mode).

    The residuals (drawn center - where H puts it) are interpolated over the ideal plane with a thin-plate spline,
    so hexes between circles follow the deviations of nearby circles.
    Returns a function (ideal points -> pixel corrections), or None if it cannot be fit (e.g. too few points).
    """
    ideal_points = np.asarray(ideal_points, dtype=float).reshape(-1, 2)
    residuals = np.asarray(image_points, dtype=float).reshape(-1, 2) - project_points(H, ideal_points)
    try:
        return RBFInterpolator(ideal_points, residuals, kernel="thin_plate_spline", degree=1)
    except (ValueError, np.linalg.LinAlgError):
        return None


def project_points(H, points) -> np.ndarray:
    """Apply a 3x3 transform to an array of (x, y) points."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ H.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def map_lattice_points(H, points, warp=None) -> np.ndarray:
    """Map ideal lattice points into the image: the transform H, plus the optional smooth warp correction."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    mapped = project_points(H, points)
    return mapped if warp is None else mapped + warp(points)


def compute_hex_centroids(H, lattice: dict, hex_offsets: dict = None, warp=None) -> dict[int, tuple]:
    """
    Map the 49 ideal hex centroids into the image, then add any manual (dx, dy) pixel offsets
    (e.g. to fine-tune the reward port hexes).
    """
    hex_offsets = hex_offsets or {}
    hexes = list(range(1, NUM_HEXES + 1))
    mapped = map_lattice_points(H, [lattice[hex_id] for hex_id in hexes], warp)
    centroids = {}
    for hex_id, (x, y) in zip(hexes, mapped):
        dx, dy = hex_offsets.get(hex_id, (0, 0))
        centroids[hex_id] = (float(x + dx), float(y + dy))
    return centroids


def get_hex_outline(H, center, offset=(0, 0), warp=None) -> np.ndarray:
    """Return the 6 mapped vertices of the hex at this ideal center (perspective-warped)."""
    return map_lattice_points(H, np.asarray(center) + HEX_VERTEX_OFFSETS, warp) + np.asarray(offset)


def get_rim_outline(H, center, warp=None) -> np.ndarray:
    """Return the mapped inscribed circle (cylinder rim) of the hex at this ideal center."""
    return map_lattice_points(H, np.asarray(center) + RIM_OFFSETS, warp)


def get_output_paths(video_file_path: str, output_dir: str) -> tuple[str, str]:
    """
    Return (csv_path, session_path) in output_dir, named after the folder containing the video
    (e.g. .../2026-09-04/Behav_Vid0.avi -> 2026-09-04_hex_coordinates_circles.csv,
    2026-09-04_hex_circles_session.json). The "_circles" suffix tells these apart from the original
    clicking notebook's files ({session}_hex_coordinates.csv), so they never overwrite each other.
    """
    prefix = os.path.basename(os.path.dirname(os.path.abspath(video_file_path)))
    return (os.path.join(output_dir, f"{prefix}_hex_coordinates_circles.csv"),
            os.path.join(output_dir, f"{prefix}_hex_circles_session.json"))


def save_hex_centroids_csv(centroids: dict, csv_path: str) -> None:
    """
    Save {hex: (x, y)} as a csv with columns hex, x, y (the format expected by add_hex_centroids).
    Coordinates are rounded to whole pixels, matching the original clicking notebook's integer output.
    """
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["hex", "x", "y"])
        for hex_id in sorted(centroids):
            x, y = centroids[hex_id]
            writer.writerow([hex_id, int(round(x)), int(round(y))])


def _parse_key(key):
    """Session files store keys as strings: '12' -> hex 12, 'P3' -> permanent barrier P3."""
    return int(key) if str(key).isdigit() else str(key)


def _circle_polyline(cx, cy, r, num_points=64) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, num_points + 1)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _enable_high_dpi():
    """Render the window at full resolution on scaled (high-DPI) Windows displays instead of blurry upscaling."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # system DPI aware
        except (AttributeError, OSError):
            pass


# ----------------------------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------------------------

class HexCentroidApp:
    """
    Tk window for drawing barrier circles on a video frame and fitting hex centroids.

    Left: the video frame (zoom with the scroll wheel or the toolbar).
    Right: a schematic of the maze (highlights the next suggested position; click any position to choose it),
    the list of drawn circles, and controls.

    The csv and session files are saved in output_dir (see get_output_paths).
    If the session file already exists, it is loaded so you can keep editing.

    Drawing performance: all overlays are a fixed set of matplotlib artists whose data is updated
    (not recreated), and everything that follows the mouse (circle being drawn, dragged handles)
    is drawn with blitting, so only those artists are redrawn on top of a cached background.
    """

    def __init__(self, video_file_path: str, output_dir: str, view_angle: int = 1, frame_number: int = 100):
        self.video_file_path = video_file_path
        self.output_dir = output_dir
        self.output_csv_path, self.session_path = get_output_paths(video_file_path, output_dir)
        self.view_angle = view_angle
        self.frame_number = frame_number

        self.lattice = get_lattice_positions(view_angle)
        self.barrier_order = get_permanent_barrier_keys(self.lattice)

        # Drawn circles: key -> 3 rim points [[x, y], [x, y], [x, y]]
        self.anchors = {}
        # Positions whose cylinder is hidden, accepted as "use the predicted position" (not used for the fit)
        self.predicted = set()
        # Manual pixel offsets for individual hexes (e.g. reward ports): hex -> (dx, dy)
        self.hex_offsets = {}
        # True: centroids from the perfect fit. False (default): smoothly warped to pass through every drawn circle.
        self.use_fit = False
        self.centroids = None  # filled in when the window is closed

        # Interaction state
        self.mode = "idle"  # "draw", "edit", "offset" or "idle"
        self.target = None  # key we are drawing a circle for
        self.selected = None  # key of the selected circle (edit mode)
        self.offset_hex = None  # hex we are fine-tuning (offset mode)
        self.outline_scale = 1.0  # visual-only scale of the fine-tuned hex outline (not saved)
        self._offset_base = None  # (centroid, outline) of the fine-tuned hex without its manual offset
        self.pending = []  # rim points clicked so far for the circle being drawn
        self._drag = None
        self._space_held = False
        self._space_release_job = None
        self._dirty = False
        self._image_background = None
        self._blit_background = None
        self._map_state = None

        self.frame = self._read_frame(frame_number)
        self._build_window()
        if os.path.exists(self.session_path):
            self._load_session(self.session_path)
        self._start_drawing(self._next_suggested_key())

    # ----- Public -----

    def run(self) -> dict:
        """Show the window and block until it is closed. Returns {hex: (x, y)} or None if no fit."""
        # Bring the window to the front (on macOS it otherwise often opens behind the browser running jupyter)
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(300, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()
        self.root.mainloop()
        return self.centroids

    # ----- Fit -----

    def _fit(self):
        """Returns (H, {key: corrected rim center in the image}) or (None, {})."""
        if not self.anchors:
            return None, {}
        keys = list(self.anchors)
        H, centers = fit_lattice_transform_from_rims([self.lattice[key] for key in keys],
                                                     [self.anchors[key] for key in keys])
        return H, ({} if H is None else dict(zip(keys, centers)))

    def _mapping(self):
        """
        Returns (H, centers, warp). warp is the smooth "follow circles" correction,
        or None in perfect fit mode (or if it cannot be fit).
        """
        H, centers = self._fit()
        warp = None
        if H is not None and not self.use_fit and len(centers) >= 3:
            keys = list(centers)
            warp = fit_residual_warp(H, [self.lattice[key] for key in keys], [centers[key] for key in keys])
        return H, centers, warp

    def get_transform(self):
        return self._fit()[0]

    def get_centroids(self):
        H, _, warp = self._mapping()
        return None if H is None else compute_hex_centroids(H, self.lattice, self.hex_offsets, warp)

    def _circle(self, key):
        return circle_from_3_points(*self.anchors[key])

    def _residuals(self, H, centers) -> dict:
        """Distance (px) between each drawn rim center and where the perfect fit puts that lattice position."""
        if H is None:
            return {}
        keys = list(centers)
        predicted = project_points(H, [self.lattice[key] for key in keys])
        return {key: float(np.hypot(*(centers[key] - p))) for key, p in zip(keys, predicted)}

    # ----- Video -----

    def _read_frame(self, frame_number):
        cap = cv2.VideoCapture(self.video_file_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video at {self.video_file_path}")
        self.num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"Could not read frame {frame_number} from {self.video_file_path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _change_frame(self):
        try:
            frame_number = int(self.frame_var.get())
            self.frame = self._read_frame(frame_number)
        except (ValueError, FileNotFoundError) as e:
            messagebox.showerror("Frame", str(e))
            return
        self.frame_number = frame_number
        self.image.set_data(self.frame)
        self._dirty = True
        self._refresh()
        self.canvas.draw_idle()  # re-render the new frame

    # ----- Window layout -----

    def _build_window(self):
        _enable_high_dpi()
        self.root = tk.Tk()
        self.root.title(f"Hex centroids - {self.video_file_path}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        left = ttk.Frame(self.root)
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(self.root, padding=4)
        right.grid(row=0, column=1, sticky="ns")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Video frame
        self.fig = Figure(figsize=(9, 7), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.image = self.ax.imshow(self.frame)
        self.ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.toolbar = NavigationToolbar2Tk(self.canvas, left, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        # Give the frame keyboard focus whenever the mouse is over it (for shortcuts)
        self.canvas.get_tk_widget().bind("<Enter>", lambda e: self.canvas.get_tk_widget().focus_set())
        self._create_overlay_artists()
        for event, handler in [("button_press_event", self._on_press), ("motion_notify_event", self._on_motion),
                               ("button_release_event", self._on_release), ("scroll_event", self._on_scroll),
                               ("key_press_event", self._on_key), ("key_release_event", self._on_key_release),
                               ("draw_event", self._on_draw)]:
            self.canvas.mpl_connect(event, handler)

        # Maze schematic
        self.map_fig = Figure(figsize=(3.8, 3.4), dpi=100)
        self.map_ax = self.map_fig.add_axes([0, 0, 1, 1])
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=right)
        self.map_canvas.get_tk_widget().pack(fill=tk.X)
        self.map_canvas.mpl_connect("button_press_event", self._on_map_click)
        self._draw_map()

        self.target_label = ttk.Label(right, font=("TkDefaultFont", 10, "bold"))
        self.target_label.pack(fill=tk.X, pady=(4, 2))

        # List of drawn circles
        list_frame = ttk.Frame(right)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(list_frame, height=12, font="TkFixedFont", exportselection=False)
        scrollbar = ttk.Scrollbar(list_frame, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self._on_list_select)
        self._list_keys = []

        buttons = ttk.Frame(right)
        buttons.pack(fill=tk.X, pady=2)
        ttk.Button(buttons, text="Draw next", command=lambda: self._start_drawing(self._next_suggested_key())
                   ).grid(row=0, column=0, sticky="ew")
        ttk.Button(buttons, text="Redraw selected", command=self._redraw_selected).grid(row=0, column=1, sticky="ew")
        ttk.Button(buttons, text="Delete selected", command=self._delete_selected).grid(row=0, column=2, sticky="ew")
        ttk.Button(buttons, text="Use predicted (u)", command=self._use_predicted).grid(row=1, column=0, sticky="ew")

        # Show/hide the fitted hexes (press 'p' on the frame too). Hold space on the frame to hide all overlays.
        self.show_preview = True
        self.show_circles = tk.BooleanVar(value=True)
        toggles = ttk.Frame(right)
        toggles.pack(fill=tk.X, pady=2)
        self.preview_button = ttk.Button(toggles, command=self._toggle_preview)
        self.preview_button.pack(side=tk.LEFT)
        ttk.Checkbutton(toggles, text="Show circles", variable=self.show_circles,
                        command=self._refresh).pack(side=tk.LEFT)

        # Perfect fit (regular maze) or follow the drawn circles. Also toggled with 'f' on the frame.
        self.use_fit_var = tk.BooleanVar(value=self.use_fit)
        ttk.Checkbutton(right, text="Perfect fit (f)   [off: follow drawn circles]", variable=self.use_fit_var,
                        command=self._on_fit_mode_change).pack(fill=tk.X, pady=2)

        # Fine-tune individual hexes (mostly the reward ports)
        offset_frame = ttk.LabelFrame(right, text="Fine-tune a hex centroid (e.g. ports 1/2/3)", padding=3)
        offset_frame.pack(fill=tk.X, pady=2)
        self.offset_var = tk.StringVar(value="1")
        ttk.Combobox(offset_frame, textvariable=self.offset_var, width=4, state="readonly",
                     values=[str(h) for h in REWARD_PORT_HEXES]
                     + [str(h) for h in range(1, NUM_HEXES + 1) if h not in REWARD_PORT_HEXES]
                     ).pack(side=tk.LEFT)
        ttk.Button(offset_frame, text="Fine-tune", command=self._start_offset).pack(side=tk.LEFT)
        ttk.Button(offset_frame, text="Reset", command=self._reset_offset).pack(side=tk.LEFT)

        frame_row = ttk.Frame(right)
        frame_row.pack(fill=tk.X, pady=2)
        ttk.Label(frame_row, text="Video frame").pack(side=tk.LEFT)
        self.frame_var = tk.StringVar(value=str(self.frame_number))
        ttk.Spinbox(frame_row, from_=0, to=max(self.num_video_frames - 1, 0), increment=100,
                    textvariable=self.frame_var, width=8).pack(side=tk.LEFT)
        ttk.Button(frame_row, text="Load frame", command=self._change_frame).pack(side=tk.LEFT)

        save_row = ttk.Frame(right)
        save_row.pack(fill=tk.X, pady=2)
        ttk.Button(save_row, text="Save CSV", command=self._save_csv).pack(side=tk.LEFT)
        ttk.Button(save_row, text="Save session", command=self._save_session).pack(side=tk.LEFT)
        ttk.Button(save_row, text="Load other session...", command=lambda: self._load_session()).pack(side=tk.LEFT)

        ttk.Label(right, justify=tk.LEFT, foreground="gray25", text=(
            "Draw: left-click 3 points on a cylinder rim. Right-click or Backspace: remove last point.\n"
            "u: cylinder hidden, use its predicted position instead.\n"
            "Edit: select a circle, drag its handles, arrows move (shift = fine), +/- radius, Delete.\n"
            "Hold space: hide all overlays. p: show/hide fitted hexes. f: perfect fit on/off.\n"
            "Scroll: zoom. Toolbar zoom/pan disables clicking until turned off.")).pack(fill=tk.X, pady=(4, 0))

        self.status = ttk.Label(self.root, relief=tk.SUNKEN, anchor="w", padding=2)
        self.status.grid(row=1, column=0, columnspan=2, sticky="ew")

    def _create_overlay_artists(self):
        """
        Create all overlay artists once. _refresh only updates their data and visibility,
        which is much faster than removing and re-adding hundreds of artists on every change.
        """
        ax = self.ax
        # Fitted hexes: outlines, centroids, labels
        self._hex_lines = ax.add_collection(LineCollection([], linewidths=0.8), autolim=False)
        self._centroid_dots, = ax.plot([], [], ".", color="orange", ms=4)
        self._port_dots, = ax.plot([], [], ".", color="magenta", ms=4)
        self._hex_labels = {hex_id: ax.text(0, 0, str(hex_id), fontsize=7, ha="center", va="bottom", visible=False,
                                            color="magenta" if hex_id in REWARD_PORT_HEXES else "orange")
                            for hex_id in range(1, NUM_HEXES + 1)}
        # Expected rims of the permanent barriers, and of the position we are about to draw
        self._rim_lines = ax.add_collection(LineCollection([], colors="white", linestyles=":", linewidths=0.8),
                                            autolim=False)
        self._target_rim, = ax.plot([], [], "--", color="darkorange", lw=1.2)
        # Drawn circles (labels are created as needed) and positions accepted as predicted
        self._circle_lines = ax.add_collection(LineCollection([], colors="cyan", linewidths=1), autolim=False)
        self._circle_centers, = ax.plot([], [], "+", color="cyan", ms=6)
        self._circle_labels = {}
        self._predicted_marks, = ax.plot([], [], "x", color="khaki", ms=7, mew=1.5)
        self._predicted_labels = {}
        # Points clicked so far for the circle being drawn
        self._pending_marks, = ax.plot([], [], "x", color="lime", ms=7, mew=1.5)

        self._static = [self._hex_lines, self._centroid_dots, self._port_dots, *self._hex_labels.values(),
                        self._rim_lines, self._target_rim, self._circle_lines, self._circle_centers,
                        self._predicted_marks, self._pending_marks]

        # Artists that follow the mouse (redrawn on every mouse move while drawing or dragging)
        self._rubber, = ax.plot([], [], "--", color="lime", lw=1)
        self._sel_line, = ax.plot([], [], "-", color="yellow", lw=1.5)
        self._sel_handles, = ax.plot([], [], "o", color="yellow", ms=6, mfc="none", mew=1.5)
        self._scale_line, = ax.plot([], [], "-", color="red", lw=1.2)
        self._scale_handle, = ax.plot([], [], "s", color="red", ms=7, mfc="none", mew=1.5)
        self._offset_mark, = ax.plot([], [], "o", color="red", ms=10, mfc="none", mew=2)
        self._animated = [self._rubber, self._sel_line, self._sel_handles,
                          self._scale_line, self._scale_handle, self._offset_mark]

        # All overlays are "animated" (excluded from normal redraws) and drawn with blitting, see _on_draw
        for artist in self._static + self._animated:
            artist.set_animated(True)

    def _draw_map(self):
        """Draw the ideal maze once; we only recolor patches afterwards."""
        self.map_patches = {}
        for key, (x, y) in self.lattice.items():
            is_barrier = isinstance(key, str)
            patch = patches.RegularPolygon((x, y), numVertices=6, radius=HEX_SIDE, orientation=math.pi / 6,
                                           edgecolor="white", lw=1)
            self.map_ax.add_patch(patch)
            self.map_patches[key] = patch
            self.map_ax.text(x, y, key, ha="center", va="center", fontsize=5 if is_barrier else 6,
                             color="white" if is_barrier else "black")
        xs, ys = zip(*self.lattice.values())
        self.map_ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
        self.map_ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
        self.map_ax.set_aspect("equal")
        self.map_ax.set_axis_off()

    def _update_map(self):
        """Recolor the schematic. Only redraws it when something changed."""
        state = {}
        for key in self.map_patches:
            if key == self.target and self.mode == "draw":
                color = "darkorange"
            elif key in self.anchors:
                color = "limegreen"
            elif key in self.predicted:
                color = "khaki"
            elif isinstance(key, str):
                color = "dimgray"
            elif key in REWARD_PORT_HEXES:
                color = "plum"
            else:
                color = "lightblue"
            selected = key in (self.selected, self.offset_hex) and self.mode in ("edit", "offset")
            state[key] = (color, selected)
        if state == self._map_state:
            return
        self._map_state = state
        for key, (color, selected) in state.items():
            patch = self.map_patches[key]
            patch.set_facecolor(color)
            patch.set_edgecolor("red" if selected else "white")
            patch.set_linewidth(2 if selected else 1)
        self.map_canvas.draw_idle()

    # ----- Mode changes -----

    def _next_suggested_key(self):
        """The first permanent barrier (top to bottom, left to right) that has no circle and is not predicted."""
        return next((key for key in self.barrier_order if key not in self.anchors and key not in self.predicted),
                    None)

    def _start_drawing(self, key):
        self.pending = []
        self.offset_hex = None
        if key is None:
            self.mode, self.target = "idle", None
        else:
            self.mode, self.target, self.selected = "draw", key, None
        self._refresh()

    def _select(self, key):
        self.mode, self.selected, self.target, self.offset_hex = "edit", key, None, None
        self.pending = []
        self._refresh()

    def _redraw_selected(self):
        if self.selected is not None and self.mode == "edit":
            self._start_drawing(self.selected)

    def _delete_selected(self):
        if self.mode == "edit" and (self.selected in self.anchors or self.selected in self.predicted):
            self.anchors.pop(self.selected, None)
            self.predicted.discard(self.selected)
            self._dirty = True
            self.selected = None
            self._start_drawing(self._next_suggested_key())

    def _use_predicted(self):
        """The cylinder at this position is hidden: accept its predicted position and move on."""
        key = self.target if self.mode == "draw" else self.selected if self.mode == "edit" else None
        if key is None or key in self.predicted:
            return
        if self.get_transform() is None:
            self._set_status("Need a fit first (draw at least 4 circles) before using predicted positions.")
            return
        if key in self.anchors and not messagebox.askyesno(
                "Use predicted", f"Remove the circle drawn for {key} and use its predicted position instead?"):
            return
        self.anchors.pop(key, None)
        self.predicted.add(key)
        self._dirty = True
        self._start_drawing(self._next_suggested_key())

    def _start_offset(self):
        self.mode, self.offset_hex = "offset", int(self.offset_var.get())
        self.selected, self.target, self.pending = None, None, []
        self.outline_scale = 1.0
        self._refresh()

    def _reset_offset(self):
        self.hex_offsets.pop(int(self.offset_var.get()), None)
        self.outline_scale = 1.0
        self._dirty = True
        self._refresh()

    def _toggle_preview(self):
        self.show_preview = not self.show_preview
        self._refresh()

    def _on_fit_mode_change(self):
        self.use_fit = bool(self.use_fit_var.get())
        self._dirty = True
        self._refresh()

    # ----- Blitting -----
    # Rendering the (upscaled) video frame is by far the slowest part of a redraw (~0.3 s on a large high-DPI
    # window), so it is only rendered on a full redraw (zoom, pan, resize, new frame) and cached:
    #   - _image_background: just the video frame
    #   - _overlay_background: video frame + overlays (fit, circles, ...), refreshed after any state change
    # Artists that follow the mouse are drawn on top of _overlay_background on every mouse move.

    def _on_draw(self, event):
        """After every full redraw: cache the frame, draw the overlays, cache that, draw the mouse artists."""
        self._image_background = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_artists(self._static_artists())
        self._blit_background = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_artists(self._animated)

    def _static_artists(self):
        return self._static + list(self._circle_labels.values()) + list(self._predicted_labels.values())

    def _draw_artists(self, artists):
        for artist in artists:
            self.ax.draw_artist(artist)

    def _redraw_overlays(self):
        """Redraw the overlays on top of the cached video frame (no need to re-render the frame)."""
        if self._blit_background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._image_background)
        self._draw_artists(self._static_artists())
        self._blit_background = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_artists(self._animated)
        self.canvas.blit(self.fig.bbox)

    def _blit(self):
        """Redraw only the artists that follow the mouse on top of the cached frame + overlays."""
        if self._blit_background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._blit_background)
        self._draw_artists(self._animated)
        self.canvas.blit(self.fig.bbox)

    # ----- Mouse / keyboard on the video frame -----

    def _pixel_distance(self, p, q):
        """Distance between two data points in screen pixels (so hit-testing works at any zoom)."""
        a, b = self.ax.transData.transform([p, q])
        return float(np.hypot(*(a - b)))

    def _offset_geometry(self):
        """(centroid, outline) of the fine-tuned hex including its current manual offset, or None."""
        if self._offset_base is None:
            return None
        offset = np.array(self.hex_offsets.get(self.offset_hex, (0, 0)), dtype=float)
        centroid, outline = self._offset_base
        return centroid + offset, outline + offset

    def _on_press(self, event):
        if event.inaxes is not self.ax or self.toolbar.mode != "":
            return
        self.canvas.get_tk_widget().focus_set()
        point = (event.xdata, event.ydata)

        if event.button == 3 and self.mode == "draw" and self.pending:
            self.pending.pop()
            self._refresh()
        elif event.button != 1:
            return
        elif self.mode == "draw":
            self.pending.append(list(point))
            if len(self.pending) == 3:
                try:
                    circle_from_3_points(*self.pending)
                except ValueError as e:
                    self.pending.pop()
                    self._set_status(str(e))
                    return
                self.anchors[self.target] = self.pending
                self.predicted.discard(self.target)
                self._dirty = True
                self._start_drawing(self._next_suggested_key())
            else:
                self._refresh()
        elif self.mode == "edit" and self.selected in self.anchors:
            for i, handle in enumerate(self.anchors[self.selected]):
                if self._pixel_distance(handle, point) < 10:
                    self._drag = ("handle", i)
                    return
        elif self.mode == "offset" and self._offset_base is not None:
            centroid, outline = self._offset_geometry()
            scale_handle = centroid + (outline[0] - centroid) * self.outline_scale
            if self._pixel_distance(scale_handle, point) < 10:
                self._drag = ("scale",)
            elif self._pixel_distance(centroid, point) < 15:
                self._drag = ("offset",)

    def _on_motion(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        point = np.array([event.xdata, event.ydata])
        if self._drag is not None and self._drag[0] == "handle":
            # Only the dragged circle follows the mouse; the fit updates when the handle is released
            self.anchors[self.selected][self._drag[1]] = list(point)
            self._dirty = True
            self._update_selected_artists()
            self._blit()
        elif self._drag is not None and self._drag[0] == "offset":
            # The centroid follows the mouse; everything else updates when it is released
            self.hex_offsets[self.offset_hex] = tuple(float(v) for v in point - self._offset_base[0])
            self._dirty = True
            self._update_scale_artists()
            self._update_target_label()
            self._blit()
        elif self._drag is not None and self._drag[0] == "scale":
            centroid, outline = self._offset_geometry()
            self.outline_scale = max(np.hypot(*(point - centroid)) / np.hypot(*(outline[0] - centroid)), 0.1)
            self._update_scale_artists()
            self._update_target_label()
            self._blit()
        elif self.mode == "draw" and self.pending:
            self._update_rubber(point)
            self._blit()

    def _on_release(self, event):
        if self._drag is not None:
            self._drag = None
            self._refresh()

    def _on_scroll(self, event):
        """Zoom in/out around the mouse position."""
        if event.inaxes is not self.ax:
            return
        factor = 1 / 1.25 if event.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(event.xdata + (x0 - event.xdata) * factor, event.xdata + (x1 - event.xdata) * factor)
        self.ax.set_ylim(event.ydata + (y0 - event.ydata) * factor, event.ydata + (y1 - event.ydata) * factor)
        self.canvas.draw_idle()

    def _on_key(self, event):
        key = event.key or ""
        step = 0.25 if key.startswith("shift+") else 1.0
        direction = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}.get(key.replace("shift+", ""))

        if key in (" ", "space"):
            # Linux (X11) key repeat sends release + press pairs while the key is held: cancel the pending release
            if self._space_release_job is not None:
                self.root.after_cancel(self._space_release_job)
                self._space_release_job = None
            # Holding the key sends repeated presses, only redraw on the first one
            if self._space_held:
                return
            self._space_held = True
        elif key == "p":
            self.show_preview = not self.show_preview
        elif key == "f":
            self.use_fit_var.set(not self.use_fit_var.get())
            self._on_fit_mode_change()
            return
        elif key == "u":
            self._use_predicted()
            return
        elif key == "escape":
            self.pending = []
        elif self.mode == "draw" and key in ("delete", "backspace"):
            # Same as right-click: remove the last clicked point (for trackpads without a right button)
            if not self.pending:
                return
            self.pending.pop()
        elif self.mode == "edit" and key in ("delete", "backspace"):
            self._delete_selected()
            return
        elif self.mode == "edit" and self.selected in self.anchors:
            points = np.array(self.anchors[self.selected], dtype=float)
            if direction is not None:
                points += np.array(direction) * step
            elif key in ("+", "=", "-"):
                # Grow/shrink the circle by moving the rim points away from/toward the center
                cx, cy, r = self._circle(self.selected)
                new_r = max(r + (0.5 if key in ("+", "=") else -0.5), 1)
                points = np.array([cx, cy]) + (points - [cx, cy]) * new_r / r
            else:
                return
            self.anchors[self.selected] = points.tolist()
            self._dirty = True
        elif self.mode == "offset" and direction is not None:
            dx, dy = self.hex_offsets.get(self.offset_hex, (0, 0))
            self.hex_offsets[self.offset_hex] = (dx + direction[0] * step, dy + direction[1] * step)
            self._dirty = True
        elif self.mode == "offset" and key in ("+", "=", "-"):
            self.outline_scale = max(self.outline_scale + (0.02 if key in ("+", "=") else -0.02), 0.1)
            self._update_scale_artists()
            self._update_target_label()
            self._blit()
            return
        else:
            return
        self._refresh()

    def _on_key_release(self, event):
        if event.key in (" ", "space") and self._space_held and self._space_release_job is None:
            # Wait briefly: on Linux a repeated press follows right away while the key is still held
            self._space_release_job = self.root.after(60, self._release_space)

    def _release_space(self):
        self._space_release_job = None
        self._space_held = False
        self._refresh()

    def _on_map_click(self, event):
        """Click a position on the schematic: select it if drawn (or predicted), otherwise start drawing it."""
        if event.inaxes is not self.map_ax:
            return
        key = min(self.lattice, key=lambda k: math.hypot(self.lattice[k][0] - event.xdata,
                                                        self.lattice[k][1] - event.ydata))
        if math.hypot(self.lattice[key][0] - event.xdata, self.lattice[key][1] - event.ydata) > HEX_SIDE:
            return
        if key in self.anchors or key in self.predicted:
            self._select(key)
        else:
            self._start_drawing(key)

    def _on_list_select(self, event):
        selection = self.listbox.curselection()
        if selection:
            self._select(self._list_keys[selection[0]])
            # Hand keyboard focus back to the frame so arrow keys move the circle
            self.canvas.get_tk_widget().focus_set()

    # ----- Drawing -----

    def _update_rubber(self, mouse_point):
        """Live circle through the clicked points and the mouse position while drawing."""
        points = self.pending + [list(mouse_point)]
        if len(points) == 3:
            try:
                self._rubber.set_data(*_circle_polyline(*circle_from_3_points(*points)).T)
            except ValueError:
                self._rubber.set_data(*zip(*points))
        else:
            self._rubber.set_data(*zip(*points))

    def _update_selected_artists(self):
        if self.mode == "edit" and self.selected in self.anchors:
            points = np.array(self.anchors[self.selected])
            try:
                self._sel_line.set_data(*_circle_polyline(*self._circle(self.selected)).T)
            except ValueError:
                self._sel_line.set_data([], [])
            self._sel_handles.set_data(points[:, 0], points[:, 1])
        else:
            self._sel_line.set_data([], [])
            self._sel_handles.set_data([], [])

    def _update_scale_artists(self):
        """Centroid and outline of the fine-tuned hex (the outline scale is a visual aid only, not saved)."""
        geometry = self._offset_geometry() if self.mode == "offset" else None
        if geometry is not None:
            centroid, outline = geometry
            scaled = centroid + (outline - centroid) * self.outline_scale
            closed = np.vstack([scaled, scaled[:1]])
            self._scale_line.set_data(closed[:, 0], closed[:, 1])
            self._scale_handle.set_data([scaled[0, 0]], [scaled[0, 1]])
            self._offset_mark.set_data([centroid[0]], [centroid[1]])
        else:
            self._scale_line.set_data([], [])
            self._scale_handle.set_data([], [])
            self._offset_mark.set_data([], [])

    @staticmethod
    def _update_labels_pool(pool, ax, items, visible, **text_kwargs):
        """Show one text label per (key, x, y) in items, reusing Text artists from pool (key -> Text)."""
        shown = set()
        if visible:
            for key, x, y in items:
                if key not in pool:
                    pool[key] = ax.text(0, 0, str(key), animated=True, **text_kwargs)
                pool[key].set_position((x, y))
                pool[key].set_visible(True)
                shown.add(key)
        for key, text in pool.items():
            if key not in shown:
                text.set_visible(False)

    def _refresh(self):
        """Update everything that depends on state: overlay on the frame, schematic, list, labels."""
        H, centers, warp = self._mapping()
        hidden = self._space_held  # hold space to temporarily hide all overlays
        hexes = list(range(1, NUM_HEXES + 1))

        # Hex preview from the fit: warped hex outlines + centroids, and the expected barrier rims
        show_fit = H is not None and self.show_preview and not hidden
        if show_fit:
            centers_ideal = np.array([self.lattice[hex_id] for hex_id in hexes])
            vertices = map_lattice_points(H, (centers_ideal[:, None, :] + HEX_VERTEX_OFFSETS).reshape(-1, 2), warp)
            offsets = np.array([self.hex_offsets.get(hex_id, (0, 0)) for hex_id in hexes], dtype=float)
            vertices = vertices.reshape(len(hexes), 6, 2) + offsets[:, None, :]
            self._hex_lines.set_segments([np.vstack([v, v[:1]]) for v in vertices])
            self._hex_lines.set_color(["magenta" if hex_id in REWARD_PORT_HEXES else "orange" for hex_id in hexes])
            centroids = compute_hex_centroids(H, self.lattice, self.hex_offsets, warp)
            normal = np.array([centroids[h] for h in hexes if h not in REWARD_PORT_HEXES])
            ports = np.array([centroids[h] for h in REWARD_PORT_HEXES])
            self._centroid_dots.set_data(normal[:, 0], normal[:, 1])
            self._port_dots.set_data(ports[:, 0], ports[:, 1])
            for hex_id, text in self._hex_labels.items():
                x, y = centroids[hex_id]
                text.set_position((x, y - 4))
            barrier_ideal = np.array([self.lattice[key] for key in self.barrier_order])
            rims = map_lattice_points(H, (barrier_ideal[:, None, :] + RIM_OFFSETS).reshape(-1, 2), warp)
            self._rim_lines.set_segments(list(rims.reshape(len(self.barrier_order), len(RIM_OFFSETS), 2)))
        for artist in [self._hex_lines, self._centroid_dots, self._port_dots, self._rim_lines,
                       *self._hex_labels.values()]:
            artist.set_visible(show_fit)

        # Expected rim of the position we are about to draw (once there is a fit)
        if H is not None and self.mode == "draw" and self.target is not None and not hidden:
            self._target_rim.set_data(*get_rim_outline(H, self.lattice[self.target], warp).T)
        else:
            self._target_rim.set_data([], [])

        # Drawn circles and positions accepted as predicted
        show_circles = self.show_circles.get() and not hidden
        circle_keys = [key for key in self.anchors if not (key == self.selected and self.mode == "edit")]
        circles = [self._circle(key) for key in circle_keys]
        self._circle_lines.set_segments([_circle_polyline(*circle) for circle in circles])
        self._circle_centers.set_data([c[0] for c in circles], [c[1] for c in circles])
        self._update_labels_pool(self._circle_labels, self.ax, [(key, cx + r, cy - r) for key, (cx, cy, r)
                                                               in zip(circle_keys, circles)],
                                 show_circles, color="cyan", fontsize=7)
        predicted_keys = sorted(self.predicted, key=str) if H is not None else []
        predicted_xy = map_lattice_points(H, [self.lattice[key] for key in predicted_keys], warp) \
            if predicted_keys else np.empty((0, 2))
        self._predicted_marks.set_data(predicted_xy[:, 0], predicted_xy[:, 1])
        self._update_labels_pool(self._predicted_labels, self.ax, [(key, x + 4, y - 4) for key, (x, y)
                                                                  in zip(predicted_keys, predicted_xy)],
                                 show_circles, color="khaki", fontsize=7)
        for artist in [self._circle_lines, self._circle_centers, self._predicted_marks]:
            artist.set_visible(show_circles)

        # Points clicked so far for the circle being drawn (always shown)
        if self.pending:
            xs, ys = zip(*self.pending)
            self._pending_marks.set_data(xs, ys)
        else:
            self._pending_marks.set_data([], [])
            self._rubber.set_data([], [])

        # Hex being fine-tuned: its centroid (drag to move) and outline (drag the square handle to scale)
        self._offset_base = None
        if self.mode == "offset" and H is not None:
            no_offsets = compute_hex_centroids(H, self.lattice, None, warp)
            self._offset_base = (np.array(no_offsets[self.offset_hex]),
                                 get_hex_outline(H, self.lattice[self.offset_hex], warp=warp))
        self._update_scale_artists()

        self._update_selected_artists()
        self._redraw_overlays()
        self._update_map()
        residuals = self._residuals(H, centers)
        self._update_list(residuals, H, warp)
        self._update_labels(H, residuals)

    def _update_list(self, residuals, H, warp):
        order = list(range(1, NUM_HEXES + 1)) + self.barrier_order
        self._list_keys = sorted(set(self.anchors) | self.predicted, key=lambda k: order.index(k))
        self.listbox.delete(0, tk.END)
        for i, key in enumerate(self._list_keys):
            if key in self.anchors:
                cx, cy, r = self._circle(key)
                err = f"{residuals[key]:5.1f}" if key in residuals else "    -"
                self.listbox.insert(tk.END, f"{str(key):>4} ({cx:6.1f},{cy:6.1f}) r={r:4.1f} err={err}")
                if residuals.get(key, 0) > LARGE_ERROR_PX:
                    self.listbox.itemconfig(i, foreground="red")
            else:
                if H is None:
                    position = "(     -,     -)"
                else:
                    x, y = map_lattice_points(H, [self.lattice[key]], warp)[0]
                    position = f"({x:6.1f},{y:6.1f})"
                self.listbox.insert(tk.END, f"{str(key):>4} {position} predicted")
                self.listbox.itemconfig(i, foreground="gray45")
        if self.mode == "edit" and self.selected in self._list_keys:
            index = self._list_keys.index(self.selected)
            self.listbox.selection_set(index)
            self.listbox.see(index)

    def _update_target_label(self):
        if self.mode == "draw":
            self.target_label.configure(text=f"Drawing {self.target}: point {len(self.pending) + 1} of 3"
                                             f"   (u: use predicted)")
        elif self.mode == "edit" and self.selected in self.predicted:
            self.target_label.configure(text=f"{self.selected} uses its predicted position (Redraw to draw a circle)")
        elif self.mode == "edit":
            self.target_label.configure(text=f"Editing {self.selected}")
        elif self.mode == "offset":
            dx, dy = self.hex_offsets.get(self.offset_hex, (0, 0))
            self.target_label.configure(text=f"Fine-tuning hex {self.offset_hex}: offset ({dx:+.2f}, {dy:+.2f}) px, "
                                             f"outline x{self.outline_scale:.2f}")
        else:
            self.target_label.configure(text="All permanent barriers done")

    def _update_labels(self, H, residuals):
        self._update_target_label()
        self.preview_button.configure(text="Hide fit (p)" if self.show_preview else "Show fit (p)")

        n = len(self.anchors)
        if H is None:
            fit = f"{n} circle(s): need 3 not on one line for a preview (5+ for a perspective fit)"
        else:
            errors = list(residuals.values())
            kind = "affine" if is_affine(H) else "perspective"
            predicted = f", {len(self.predicted)} predicted" if self.predicted else ""
            output = "perfect fit" if self.use_fit else "follow circles"
            fit = (f"Output: {output}   |   Fit: {kind} ({n} circles{predicted}), "
                   f"mean error {np.mean(errors):.2f} px, max {np.max(errors):.2f} px")
            num_large = sum(error > LARGE_ERROR_PX for error in errors)
            if num_large:
                fit += f"   |   {num_large} circle(s) > {LARGE_ERROR_PX:g} px (red in the list)"
        self._set_status(fit)

    def _set_status(self, text):
        self.status.configure(text=text)

    # ----- Saving / loading -----

    def _save_csv(self):
        centroids = self.get_centroids()
        if centroids is None:
            messagebox.showerror("Save CSV", "Not enough circles for a fit yet.")
            return
        if is_affine(self.get_transform()) and not messagebox.askyesno(
                "Save CSV", "The fit is affine (no perspective correction) because there are too few circles. "
                            "Save anyway?"):
            return
        path = self.output_csv_path
        if os.path.exists(path) and not messagebox.askyesno("Save CSV", f"{path}\nalready exists. Overwrite?"):
            return
        os.makedirs(self.output_dir, exist_ok=True)
        save_hex_centroids_csv(centroids, path)
        output = "perfect fit" if self.use_fit else "follow circles"
        self._set_status(f"Saved hex centroids ({output}) to {path}")

    def _session_dict(self):
        return {
            "video_file_path": self.video_file_path,
            "frame_number": self.frame_number,
            "view_angle": self.view_angle,
            "use_fit": self.use_fit,
            "anchors": {str(key): points for key, points in self.anchors.items()},
            "predicted": [str(key) for key in sorted(self.predicted, key=str)],
            "hex_offsets": {str(hex_id): list(offset) for hex_id, offset in self.hex_offsets.items()},
        }

    def _save_session(self):
        os.makedirs(self.output_dir, exist_ok=True)
        with open(self.session_path, "w", encoding="utf-8") as f:
            json.dump(self._session_dict(), f, indent=2)
        self._dirty = False
        self._set_status(f"Saved session to {self.session_path}")
        return True

    def _load_session(self, path=None):
        """
        Load circles and offsets from a session file (e.g. from another day with the same maze/camera position).
        Saving still writes to this video's session file, so the loaded file is never modified.
        """
        path = path or filedialog.askopenfilename(initialdir=self.output_dir, filetypes=[("JSON", "*.json")])
        if not path:
            return
        with open(path, encoding="utf-8") as f:
            session = json.load(f)
        if session.get("view_angle", self.view_angle) != self.view_angle:
            messagebox.showwarning("Load session", f"Session view_angle is {session['view_angle']} but this window "
                                   f"uses {self.view_angle}. Circles are loaded by name; check the preview.")
        self.anchors = {_parse_key(key): points for key, points in session.get("anchors", {}).items()
                        if _parse_key(key) in self.lattice}
        self.predicted = {_parse_key(key) for key in session.get("predicted", [])
                          if _parse_key(key) in self.lattice and _parse_key(key) not in self.anchors}
        self.hex_offsets = {int(hex_id): tuple(offset) for hex_id, offset in session.get("hex_offsets", {}).items()}
        self.use_fit = bool(session.get("use_fit", False))
        self.use_fit_var.set(self.use_fit)
        # Loading this video's own session is not an unsaved change, loading another one is
        self._dirty = os.path.abspath(path) != os.path.abspath(self.session_path)
        self._start_drawing(self._next_suggested_key())

    def _on_close(self):
        if self._dirty and (self.anchors or self.predicted):
            answer = messagebox.askyesnocancel("Close", f"Save session (circles) before closing?\n{self.session_path}")
            if answer is None:
                return
            if answer:
                self._save_session()
        self.centroids = self.get_centroids()
        self.root.quit()
        self.root.destroy()
