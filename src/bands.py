"""Band order and class definitions shared by every part of the project.

EuroSAT_MS .tif files store the 13 Sentinel-2 L1C bands in alphabetical order, so B8A is LAST
(checked in Part1: channel 9 has a mean of ~12 DN = cirrus B10).
"""

BANDS_13 = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B10', 'B11', 'B12', 'B8A']
BANDS_12 = [b for b in BANDS_13 if b != 'B10']          # Level-2A has no B10 (cirrus)
DROP_B10 = [i for i, b in enumerate(BANDS_13) if b != 'B10']   # X13[:, DROP_B10] -> 12 bands, same order as BANDS_12

# Google Earth Engine names for the same bands, in the SAME order as BANDS_13
GEE_BANDS_13 = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12', 'B8A']

EUROSAT_CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
                   'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

# Shared label set used for the Europe -> Algeria transfer test.
# EuroSAT and Algeria do not have the same classes (no shrubland / bare soil in EuroSAT),
# so both are mapped to 5 shared classes; 'Other' (index 5) exists only in the Algerian set
# and is used for the unknown-class rejection test.
SHARED_CLASSES = ['Forest', 'Crops', 'Grass', 'BuiltUp', 'Water', 'Other']

EUROSAT_TO_SHARED = {
    'AnnualCrop': 'Crops', 'PermanentCrop': 'Crops',
    'Forest': 'Forest',
    'HerbaceousVegetation': 'Grass', 'Pasture': 'Grass',
    'Highway': 'BuiltUp', 'Industrial': 'BuiltUp', 'Residential': 'BuiltUp',
    'River': 'Water', 'SeaLake': 'Water',
}

# ESA WorldCover v200 (2021) codes -> shared classes. Used only as a HINT for labelling:
# every Algerian test patch is still checked by eye.
WORLDCOVER_TO_SHARED = {
    10: 'Forest',    # tree cover
    20: 'Other',     # shrubland (Algerian maquis: no EuroSAT class)
    30: 'Grass',     # grassland
    40: 'Crops',     # cropland
    50: 'BuiltUp',   # built-up
    60: 'Other',     # bare / sparse vegetation
    70: 'Other',     # snow and ice
    80: 'Water',     # permanent water bodies
    90: 'Other',     # herbaceous wetland
    95: 'Other',     # mangroves
    100: 'Other',    # moss and lichen
}


def eurosat_to_shared_index(y):
    """EuroSAT label indices (0..9) -> shared label indices (0..4)."""
    import numpy as np
    lut = np.array([SHARED_CLASSES.index(EUROSAT_TO_SHARED[c]) for c in EUROSAT_CLASSES])
    return lut[np.asarray(y)]
