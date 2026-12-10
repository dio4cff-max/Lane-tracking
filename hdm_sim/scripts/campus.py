"""Geometry of the test campus, shared by the world generator and the plot.

Robot starts at (0, 0) heading +x on a 4 m walkway: building wall on the
left (y = +1.8), 0.15 m curb on the right (y = -2.2). Keep left, so the
reference is the centre of the left half (y = 0.8).

Along the way (x):
  4.0   cart parked against the right curb, sticking 0.6 m into the path
  8.0   doorway niche on the left (0.6 m wide, 0.3 m deep) - must NOT count as an opening
  11.0  wheelchair standing in the left lane - pass on the right, return left
  14-16 opening 1 on the left (alley)
  18-22 walkway widens on the right (curb steps out to y = -3.6)
  24-26.5 opening 2 on the left - route "left@2" turns in here
  alley 2: person standing in the middle at y = 9 - stop smoothly before them
"""

# (name, x0, x1, y0, y1, height, rgba)
BOXES = [
    ("bldg_A", -4.0, 8.0, 1.8, 12.0, 6.0, "0.78 0.80 0.84 1"),
    ("bldg_A_niche", 8.0, 8.6, 2.1, 12.0, 6.0, "0.78 0.80 0.84 1"),
    ("bldg_B", 8.6, 14.0, 1.8, 12.0, 6.0, "0.74 0.77 0.82 1"),
    ("bldg_C", 16.0, 24.0, 1.8, 12.0, 6.0, "0.78 0.80 0.84 1"),
    ("bldg_D", 26.5, 42.0, 1.8, 12.0, 6.0, "0.74 0.77 0.82 1"),
    ("bldg_back", -4.0, 42.0, 15.0, 19.0, 6.0, "0.70 0.73 0.78 1"),
    ("curb_1", -4.0, 18.0, -2.5, -2.2, 0.15, "0.95 0.95 0.93 1"),
    ("curb_step_in", 18.0, 18.3, -3.6, -2.2, 0.15, "0.95 0.95 0.93 1"),
    ("curb_wide", 18.0, 22.0, -3.9, -3.6, 0.15, "0.95 0.95 0.93 1"),
    ("curb_step_out", 21.7, 22.0, -3.6, -2.2, 0.15, "0.95 0.95 0.93 1"),
    ("curb_2", 22.0, 42.0, -2.5, -2.2, 0.15, "0.95 0.95 0.93 1"),
    ("parked_cart", 3.7, 4.3, -2.2, -1.6, 1.0, "0.20 0.45 0.85 1"),
    ("wheelchair", 10.65, 11.35, 0.45, 1.15, 1.3, "0.30 0.30 0.36 1"),
]

# (name, x, y, radius, height, rgba)
CYLINDERS = [
    ("person_in_alley", 25.25, 9.0, 0.25, 1.7, "0.90 0.30 0.30 1"),
]

# Grass strips: visual only, 1 cm thick (the LiDAR sees them as ground).
GRASS = [
    ("grass_right_1", -4.0, 18.0, -8.0, -2.5),
    ("grass_right_2", 18.0, 22.0, -8.0, -3.9),
    ("grass_right_3", 22.0, 42.0, -8.0, -2.5),
]

START = (0.0, 0.0, 0.0)
ROUTE = "left@2"
KEEP_LEFT_REF_Y = 0.8
