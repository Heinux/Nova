# 🌌 Zenith Scanner - Realise how God is powerful

Find when celestial objects pass directly overhead at any location on Earth.

"And angels which kept not their own principality, but left their proper habitation, he hath kept in everlasting bonds under darkness unto the judgment of the great day." 
Jude Chapter 1 verse 6

"Observe everything that takes place in the heaven, how they do not change their orbits, and the luminaries which are in the heaven, how they all rise and set in order each in its season, and transgress not against their appointed order."
1 Enoch Chapter 2 Verse 1

## What It Does

Scans through time to detect when astronomical objects (stars, planets, galaxies) align with the zenith point (directly above you).

## Installation

### 1. Install Python

Download from [python.org](https://www.python.org/downloads/) (Python 3.8+)

**Windows users**: Check "Add Python to PATH" during installation

### 2. Install Dependencies

```bash
pip install numpy skyfield colorama
```

### 3. Run the Script

```bash
python zenith_scanner.py
```

The script will automatically download required NASA ephemeris files (~300MB each) on first run.

## Configuration

Edit the `main()` function in the script:

```python
# Your location
LAT, LON = 30, -31  # Latitude, Longitude in degrees

# Time range to scan
START_YEAR, END_YEAR = 2025, 2027

# Scanning precision
coarse_step_hours=1,        # Faster but less precise
fine_step_minutes=1,        # Slower but more precise
coarse_angle_tolerance=1.0, # Initial search radius (degrees)
fine_angle_tolerance=0.1,   # Final match tolerance (degrees)
```

## Understanding Output

```
Object          Time (UTC)          │ Sep(°)     │ Moon    │ Spx │ Zen
● Sirius        2025-01-15 03:45    │ Δ0.000234° │ ☾ 67.3% │ S:Canis Major │ Z:Orion
```

**Colors:**
- 🔴 Red (●): Very close (<0.001°)
- 🟡 Yellow (◐): Close (<0.01°)
- 🟢 Green (○): Moderate

**Columns:**
- **Sep**: Angular distance from zenith
- **Moon**: Lunar illumination percentage
- **Spx**: Constellation from Sphinx viewpoint
- **Zen**: Constellation at your zenith

## Example Locations

```python
LAT, LON = 30.0444, 31.2357   # Cairo, Egypt
LAT, LON = 40.7128, -74.0060  # New York, USA
LAT, LON = 51.5074, -0.1278   # London, UK
LAT, LON = -33.8688, 151.2093 # Sydney, Australia
```

## Troubleshooting

**"ModuleNotFoundError"**: Run `pip install numpy skyfield colorama`

**No encounters found**: Increase tolerance values or check your `object_to_scan` dictionary

**Memory issues**: Reduce year range or increase step sizes

## Credits

- NASA JPL for ephemeris data
- Skyfield astronomy library by Brandon Rhodes

---