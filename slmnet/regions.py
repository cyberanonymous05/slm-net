"""Curated 4x4-degree ocean windows (SW corner lat0, lon0) covering the main seafloor morphologies.

Windows are read from NOAA ETOPO 2022 (15 arc-second) and cut into 256x256 tiles.
Splits are made *by region* so that no spatially adjacent tiles are shared across train/val/test.
"""
# name, morphology class, lat0, lon0
REGIONS = [
    # continental margins
    ("gulf_mexico_slope", "margin", 25, -92), ("us_midatlantic_margin", "margin", 35, -73),
    ("georges_bank", "margin", 39, -67), ("cascadia_margin", "margin", 43, -127),
    ("norwegian_margin", "margin", 64, 2), ("rockall_trough", "margin", 56, -14),
    ("biscay_margin", "margin", 44, -10), ("patagonia_margin", "margin", -46, -58),
    ("brazil_margin", "margin", -26, -42), ("west_africa_margin", "margin", 18, -21),
    ("nw_australia_shelf", "margin", -20, 114), ("nazare_canyon", "margin", 38, -12),
    ("congo_fan", "margin", -8, 8),
    # spreading ridges
    ("mar_north", "ridge", 30, -44), ("mar_equatorial", "ridge", 0, -18), ("mar_south", "ridge", -28, -16),
    ("reykjanes_ridge", "ridge", 58, -34), ("epr_south", "ridge", -20, -116), ("swir", "ridge", -40, 38),
    ("central_indian_ridge", "ridge", -10, 64), ("juan_de_fuca", "ridge", 46, -131),
    ("carlsberg_ridge", "ridge", 8, 56), ("pacific_antarctic_ridge", "ridge", -56, -150),
    # trenches / subduction
    ("mariana_trench", "trench", 10, 142), ("japan_trench", "trench", 37, 143),
    ("puerto_rico_trench", "trench", 20, -67), ("peru_chile_trench", "trench", -24, -75),
    ("kermadec_trench", "trench", -32, -178), ("java_trench", "trench", -13, 106),
    ("aleutian_trench", "trench", 49, -172), ("tonga_trench", "trench", -24, -176),
    # seamounts / hotspot tracks
    ("new_england_seamounts", "seamount", 36, -62), ("emperor_seamounts", "seamount", 36, 170),
    ("louisville_ridge", "seamount", -40, -164), ("canary_seamounts", "seamount", 27, -24),
    ("south_hawaii", "seamount", 14, -158), ("shatsky_rise", "seamount", 30, 158),
    ("walvis_ridge", "seamount", -26, 0),
    # abyssal plains / basins
    ("sohm_plain", "abyssal", 32, -56), ("argentine_basin", "abyssal", -44, -50),
    ("central_pacific_abyss", "abyssal", 10, -150), ("bengal_fan", "abyssal", 6, 86),
    ("hatteras_plain", "abyssal", 30, -70), ("ne_pacific_abyss", "abyssal", 30, -140),
    ("south_atlantic_abyss", "abyssal", -34, -10), ("indian_abyss", "abyssal", -20, 80),
    # fracture zones
    ("romanche_fz", "fracture", -2, -24), ("mendocino_fz", "fracture", 38, -132),
    ("clipperton_fz", "fracture", 8, -120), ("eltanin_fz", "fracture", -56, -130),
    ("vema_fz", "fracture", 10, -46), ("kane_fz", "fracture", 22, -48),
]

# NOTE: a "hudson_canyon" window (37N,-74E) was dropped because it overlaps the test window "us_midatlantic_margin".
# Fixed, morphology-stratified split (by region).
TEST_REGIONS = {
    "us_midatlantic_margin", "rockall_trough", "congo_fan", "mar_north", "reykjanes_ridge",
    "carlsberg_ridge", "mariana_trench", "peru_chile_trench", "java_trench", "new_england_seamounts",
    "walvis_ridge", "sohm_plain", "bengal_fan", "romanche_fz", "mendocino_fz",
}
VAL_REGIONS = {
    "georges_bank", "norwegian_margin", "mar_south", "juan_de_fuca", "japan_trench",
    "louisville_ridge", "argentine_basin", "kane_fz",
}
