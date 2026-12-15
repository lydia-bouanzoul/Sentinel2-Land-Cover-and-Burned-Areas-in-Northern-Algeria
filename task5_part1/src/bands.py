"""Band constants for the fire-event tiles (Task 5). Kept identical to the team's src/bands.py.

The fire tiles are Sentinel-2 Level-2A exports with 12 bands (B10 does not exist in L2A),
stored in this exact order in every .npz of the shared Drive (algeria_processed/event_*.npz).
B8A is LAST, as everywhere in the team's files.
"""

# Order of the 12 bands inside the fire-event npz files (X, X_pre axes 1)
BANDS_12 = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B11', 'B12', 'B8A']

B12 = {b: i for i, b in enumerate(BANDS_12)}          # band name -> axis-1 index

# convenient indices
I_BLUE, I_GREEN, I_RED = B12['B02'], B12['B03'], B12['B04']
I_NIR, I_SWIR1, I_SWIR2, I_NIR8A = B12['B08'], B12['B11'], B12['B12'], B12['B8A']

# RGB quick-look picks (true colour) and the false-colour SWIR pick (burn scars look dark red)
RGB_BANDS = ('B04', 'B03', 'B02')
SWIR_FALSE_BANDS = ('B12', 'B08', 'B04')

# Sentinel-2 Level-2A Scene Classification Layer codes treated as invalid (cloud / shadow / no data)
SCL_BAD = (0, 1, 3, 8, 9, 10)      # no data, saturated, cloud shadow, cloud med/high, thin cirrus
SCL_WATER = 6

# NBR / dNBR use NIR and SWIR2 (Key & Benson 2006). We use B08 (10 m), the choice documented
# in the report; B8A (20 m upsampled) gives nearly identical ratios on these tiles.
NBR_NIR, NBR_SWIR = I_NIR, I_SWIR2

REFLECTANCE_SCALE = 10000.0         # npz stores DN = reflectance x 10000 as uint16
DNBR_BURNED = 0.27                  # Key & Benson (2006) moderate-low severity lower bound
