import math
import sys
import os
from datetime import datetime
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from urllib.request import urlretrieve

import numpy as np
from colorama import Fore, Style, init
from skyfield.api import (
    Topos, Angle, load, wgs84, position_of_radec,
    load_constellation_map, load_constellation_names
)
from skyfield.starlib import Star
from skyfield.timelib import Time

EPHEMERIS_URL_BASE = 'https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/'
EPHEMERIS_PART1 = 'de441_part-1.bsp'
EPHEMERIS_PART2 = 'de441_part-2.bsp'
EPHEMERIS_CUTOFF_YEAR = 1969


def download_ephemeris_if_needed(filename: str) -> None:
    """Download ephemeris file from NASA JPL if not present locally."""
    if os.path.exists(filename):
        return
    
    url = EPHEMERIS_URL_BASE + filename
    print(f"{Fore.CYAN}[DOWNLOAD] Fetching {filename} from NASA JPL...{Style.RESET_ALL}")
    print(f"{Fore.CYAN}[INFO] This may take several minutes (file is ~1.5GB){Style.RESET_ALL}")
    
    try:
        urlretrieve(url, filename)
        print(f"{Fore.GREEN}[SUCCESS] Downloaded {filename}{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}[ERROR] Failed to download {filename}: {e}{Style.RESET_ALL}")
        raise


@dataclass
class ScanConfig:
    """Configuration for zenith scanning operations."""
    observer_lat: float
    observer_lon: float
    sphinx_lat: float
    sphinx_lon: float
    sphinx_azimuth: float
    coarse_angle_tolerance: Angle
    fine_angle_tolerance: Angle
    object_to_scan: Dict[str, Star]
    coarse_step_hours: float = 1.0
    fine_step_minutes: float = 1.0
    verbose_output: bool = False


@dataclass
class ConstellationData:
    """Constellation and position data."""
    abbr: str
    full_name: str
    ra_hours: float
    dec_degrees: float


def calculate_antipode_wgs84(lat: float, lon: float) -> Tuple[float, float]:
    """
    Calculate antipode coordinates on WGS84 ellipsoid using iterative approach.
    
    Args:
        lat: Latitude in degrees
        lon: Longitude in degrees
        
    Returns:
        Tuple of (antipode_latitude, antipode_longitude) in degrees
    """
    a = 6378137.0
    f = 1 / 298.257223563
    e_sq = 2 * f - f * f
    
    lat_rad, lon_rad = math.radians(lat), math.radians(lon)
    sin_lat, cos_lat = math.sin(lat_rad), math.cos(lat_rad)
    
    N = a / math.sqrt(1 - e_sq * sin_lat ** 2)
    
    X = N * cos_lat * math.cos(lon_rad)
    Y = N * cos_lat * math.sin(lon_rad)
    Z = N * (1 - e_sq) * sin_lat
    
    X_anti, Y_anti, Z_anti = -X, -Y, -Z
    lon_anti = math.atan2(Y_anti, X_anti)
    p = math.sqrt(X_anti ** 2 + Y_anti ** 2)
    lat_anti = math.atan2(Z_anti, p * (1 - e_sq))
    
    for _ in range(5):
        sin_lat_anti = math.sin(lat_anti)
        N = a / math.sqrt(1 - e_sq * sin_lat_anti ** 2)
        h = p / math.cos(lat_anti) - N
        lat_anti = math.atan2(Z_anti, p * (1 - e_sq * N / (N + h)))
    
    return math.degrees(lat_anti), math.degrees(lon_anti)


class ZenithScanner:
    """High-precision astronomical zenith encounter detection system."""
    
    def __init__(self, config: ScanConfig):
        self.config = config
        self.ts = load.timescale()
        self.constellation_map = load_constellation_map()
        self.constellation_names = dict(load_constellation_names())
        
        self.planets = None
        self.earth = None
        self.sun = None
        self.moon = None
        self.current_bsp = None
        
        self._observer_location = None
        self._encounter_stats = {}
        
    def _load_ephemeris(self, year: int) -> None:
        """Load appropriate ephemeris file based on year."""
        filename = EPHEMERIS_PART1 if year <= EPHEMERIS_CUTOFF_YEAR else EPHEMERIS_PART2
        
        if self.current_bsp == filename:
            return
        
        # Download file if not present
        download_ephemeris_if_needed(filename)
            
        try:
            print(f"{Fore.CYAN}[INFO] Loading ephemeris: {filename} (year {year}){Style.RESET_ALL}")
            self.planets = load(filename)
            self.earth = self.planets['earth']
            self.sun = self.planets['sun']
            self.moon = self.planets['moon']
            self.current_bsp = filename
        except Exception as e:
            print(f"{Fore.RED}[CRITICAL] Failed to load {filename}: {e}{Style.RESET_ALL}")
            raise
            
    def _get_observer_location(self) -> Topos:
        """Get or create observer location object."""
        if self._observer_location is None:
            self._observer_location = self.earth + Topos(
                latitude_degrees=self.config.observer_lat,
                longitude_degrees=self.config.observer_lon
            )
        return self._observer_location
        
    def _format_time(self, t: Time) -> str:
        """Format Skyfield Time to readable UTC string."""
        return t.utc_iso(places=0).replace('T', ' ').replace('Z', ' UTC')
        
    def _get_constellation_data(
        self, 
        t: Time, 
        latitude: float, 
        longitude: float,
        azimuth: Optional[float] = None,
        elevation: Optional[float] = None,
        precision: int = 6
    ) -> ConstellationData:
        """
        Determine constellation and celestial coordinates for given position.
        
        Args:
            t: Skyfield Time object
            latitude: Observer latitude
            longitude: Observer longitude
            azimuth: Azimuth angle (exclusive with elevation)
            elevation: Elevation angle (exclusive with azimuth)
            precision: Decimal precision for coordinates
            
        Returns:
            ConstellationData object with celestial information
        """
        if (azimuth is None) == (elevation is None):
            raise ValueError("Specify exactly one: azimuth or elevation")
            
        alt_deg = elevation if elevation is not None else 0
        az_deg = azimuth if azimuth is not None else 0
        
        observer = wgs84.latlon(latitude, longitude)
        apparent = observer.at(t).from_altaz(alt_degrees=alt_deg, az_degrees=az_deg)
        
        ra, dec, _ = apparent.radec()
        position = position_of_radec(ra.hours, dec.degrees)
        constellation_abbr = self.constellation_map(position)
        
        return ConstellationData(
            abbr=constellation_abbr,
            full_name=self.constellation_names.get(constellation_abbr, "Unknown"),
            ra_hours=round(ra.hours, precision),
            dec_degrees=round(dec.degrees, precision)
        )
        
    def _calculate_lunar_phase(self, times: Time) -> np.ndarray:
        """Calculate lunar phase percentage for given times."""
        earth_at_times = self.earth.at(times)
        sun_astrometric = earth_at_times.observe(self.sun)
        moon_astrometric = earth_at_times.observe(self.moon)
        phase_angle = moon_astrometric.separation_from(sun_astrometric)
        k = (1.0 + np.cos(phase_angle.radians)) / 2.0
        return k * 100.0
        
    def _print_encounter(
        self,
        galaxy_name: str,
        time_str: str,
        separation: float,
        sphinx_data: ConstellationData,
        zenith_data: ConstellationData,
        lunar_phase: float
    ) -> None:
        """Print formatted encounter information with color coding."""
        if galaxy_name not in self._encounter_stats:
            self._encounter_stats[galaxy_name] = {'count': 0, 'min_sep': float('inf')}
        
        self._encounter_stats[galaxy_name]['count'] += 1
        self._encounter_stats[galaxy_name]['min_sep'] = min(
            self._encounter_stats[galaxy_name]['min_sep'], separation
        )
        
        if separation < 0.001:
            color = Fore.RED
            icon = "●"
        elif separation < 0.01:
            color = Fore.YELLOW
            icon = "◐"
        else:
            color = Fore.GREEN
            icon = "○"
        
        if self.config.verbose_output:
            print(f"{color}{icon} {galaxy_name:15} {time_str:19} │ "
                  f"Δ{separation:8.6f}° │ "
                  f"☾{lunar_phase:5.1f}% │ "
                  f"Spx:{sphinx_data.full_name:15} ({sphinx_data.ra_hours:7.3f}h,{sphinx_data.dec_degrees:+7.2f}°) │ "
                  f"Zen:{zenith_data.full_name:15} ({zenith_data.ra_hours:7.3f}h,{zenith_data.dec_degrees:+7.2f}°){Style.RESET_ALL}")
        else:
            print(f"{color}{icon} {galaxy_name:15} {time_str:19} │ "
                  f"Δ{separation:8.6f}° │ "
                  f"☾{lunar_phase:5.1f}% │ "
                  f"S:{sphinx_data.full_name} │ "
                  f"Z:{zenith_data.full_name}{Style.RESET_ALL}")
        
    def _check_encounters(
        self,
        times: Time,
        origin: Topos,
        galaxy_name: str,
        galaxy_star: Star,
        angle_tolerance: float
    ) -> None:
        """Check for encounters within specified time range and tolerance."""
        apparent_zenith = origin.at(times).from_altaz(alt_degrees=90.0, az_degrees=0.0)
        apparent_galaxy = origin.at(times).observe(galaxy_star).apparent()
        separation = apparent_zenith.separation_from(apparent_galaxy)
        
        mask = separation.radians < angle_tolerance
        if not np.any(mask):
            return
            
        matching_times = times[mask]
        matching_separations = separation.degrees[mask]
        lunar_phases = self._calculate_lunar_phase(matching_times)
        
        for t, sep, phase in zip(matching_times, matching_separations, lunar_phases):
            time_str = self._format_time(t)
            
            sphinx_data = self._get_constellation_data(
                t, self.config.sphinx_lat, self.config.sphinx_lon,
                azimuth=self.config.sphinx_azimuth
            )
            
            zenith_data = self._get_constellation_data(
                t, self.config.observer_lat, self.config.observer_lon,
                elevation=90.0
            )
            
            self._print_encounter(galaxy_name, time_str, sep, sphinx_data, zenith_data, phase)
            
    def _scan_time_range(self, start_time: Time, end_time: Time) -> None:
        """Perform two-stage coarse-to-fine scan over time range."""
        origin = self._get_observer_location()
        
        hours_step = self.config.coarse_step_hours / 24.0
        coarse_hours = np.arange(start_time.tt, end_time.tt, hours_step)
        coarse_times = self.ts.tt_jd(coarse_hours)
        
        if len(coarse_times) == 0:
            print(f"{Fore.YELLOW}[WARN] No time steps generated for range{Style.RESET_ALL}")
            return
            
        coarse_tol_rad = self.config.coarse_angle_tolerance.radians
        fine_tol_rad = self.config.fine_angle_tolerance.radians
        
        header_printed = False
        
        for galaxy_name, galaxy_star in self.config.object_to_scan.items():
            try:
                apparent_zenith = origin.at(coarse_times).from_altaz(alt_degrees=90.0, az_degrees=0.0)
                apparent_galaxy = origin.at(coarse_times).observe(galaxy_star).apparent()
                separation = apparent_zenith.separation_from(apparent_galaxy)
            except ValueError as e:
                print(f"{Fore.RED}[ERROR] Calculation failed for {galaxy_name}: {e}{Style.RESET_ALL}")
                continue
                
            mask = separation.radians < coarse_tol_rad
            if not np.any(mask):
                continue
            
            if not header_printed:
                print(f"\n{Fore.CYAN}{'Object':<15} {'Time (UTC)':<19} │ {'Sep(°)':<10} │ {'Moon':<7} │ {'Spx':<4} │ {'Zen':<3}{Style.RESET_ALL}")
                print(f"{Fore.CYAN}{'-'*15} {'-'*19} ┼ {'-'*10} ┼ {'-'*7} ┼ {'-'*4} ┼ {'-'*3}{Style.RESET_ALL}")
                header_printed = True
                
            matching_times_coarse = coarse_times[mask]
            
            for coarse_time in matching_times_coarse:
                fine_start = coarse_time.tt
                fine_end = coarse_time.tt + hours_step
                minutes_step = self.config.fine_step_minutes / (24.0 * 60.0)
                fine_steps = np.arange(fine_start, fine_end, minutes_step)
                
                if fine_steps.size == 0:
                    continue
                    
                fine_times = self.ts.tt_jd(fine_steps)
                self._check_encounters(fine_times, origin, galaxy_name, galaxy_star, fine_tol_rad)
                
    def scan_year(self, year: int) -> None:
        """Scan full year, handling ephemeris split at cutoff year."""
        print(f"\n{Fore.CYAN}{'='*70}")
        print(f"SCANNING YEAR {year}")
        print(f"{'='*70}{Style.RESET_ALL}\n")
        
        year_start_stats = {k: v['count'] for k, v in self._encounter_stats.items()}
        
        if year == EPHEMERIS_CUTOFF_YEAR:
            print(f"{Fore.MAGENTA}[SPLIT] Year {year} - Processing in two parts{Style.RESET_ALL}")
            
            try:
                self._load_ephemeris(year - 1)
                start_p1 = self.ts.utc(year, 1, 1)
                end_p1 = self.ts.utc(year, 6, 30, 23, 59, 59)
                print(f"[Part 1/2] January - June")
                self._scan_time_range(start_p1, end_p1)
            except Exception as e:
                print(f"{Fore.RED}[ERROR] Part 1 failed: {e}{Style.RESET_ALL}")
                return
                
            try:
                self._load_ephemeris(year + 1)
                start_p2 = self.ts.utc(year, 7, 1)
                end_p2 = self.ts.utc(year, 12, 31, 23, 59, 59)
                print(f"[Part 2/2] July - December")
                self._scan_time_range(start_p2, end_p2)
            except Exception as e:
                print(f"{Fore.RED}[ERROR] Part 2 failed: {e}{Style.RESET_ALL}")
                return
        else:
            try:
                self._load_ephemeris(year)
                start_time = self.ts.utc(year, 1, 1)
                end_time = self.ts.utc(year, 12, 31, 23, 59, 59)
                self._scan_time_range(start_time, end_time)
            except Exception as e:
                print(f"{Fore.RED}[ERROR] Year scan failed: {e}{Style.RESET_ALL}")
                return
        
        year_encounters = {k: self._encounter_stats[k]['count'] - year_start_stats.get(k, 0) 
                          for k in self._encounter_stats.keys()}
        total_year = sum(year_encounters.values())
        
        if total_year > 0:
            print(f"\n{Fore.CYAN}Year {year} Summary: {total_year} encounters found{Style.RESET_ALL}")
            top_objects = sorted(year_encounters.items(), key=lambda x: x[1], reverse=True)[:5]
            if top_objects:
                print(f"{Fore.CYAN}Top objects: {', '.join([f'{obj}({cnt})' for obj, cnt in top_objects if cnt > 0])}{Style.RESET_ALL}")
                
    def run_scan(self, start_year: int, end_year: int) -> None:
        """Execute scan across year range."""
        print(f"\n{Fore.GREEN}{'#'*70}")
        print(f"# ZENITH SCANNER INITIALIZED")
        print(f"# Year Range: {start_year} - {end_year}")
        print(f"# Observer: ({self.config.observer_lat:.4f}°, {self.config.observer_lon:.4f}°)")
        print(f"# Objects: {len(self.config.object_to_scan)} targets")
        print(f"# Mode: {'VERBOSE' if self.config.verbose_output else 'COMPACT'}")
        print(f"{'#'*70}{Style.RESET_ALL}\n")
        
        for year in range(start_year, end_year + 1):
            self.scan_year(year)
        
        total_encounters = sum(stats['count'] for stats in self._encounter_stats.values())
        
        print(f"\n{Fore.GREEN}{'#'*70}")
        print(f"# SCAN COMPLETED - FINAL STATISTICS")
        print(f"{'#'*70}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}Total Encounters: {total_encounters}{Style.RESET_ALL}\n")
        
        if self._encounter_stats:
            sorted_stats = sorted(self._encounter_stats.items(), 
                                 key=lambda x: (x[1]['count'], -x[1]['min_sep']), 
                                 reverse=True)
            
            print(f"{Fore.CYAN}{'Object':<20} {'Encounters':>12} {'Best Sep(°)':>15}{Style.RESET_ALL}")
            print(f"{Fore.CYAN}{'-'*20} {'-'*12} {'-'*15}{Style.RESET_ALL}")
            
            for obj_name, stats in sorted_stats[:20]:
                count = stats['count']
                min_sep = stats['min_sep']
                if min_sep < 0.001:
                    color = Fore.RED
                elif min_sep < 0.01:
                    color = Fore.YELLOW
                else:
                    color = Fore.GREEN
                print(f"{color}{obj_name:<20} {count:>12} {min_sep:>15.8f}{Style.RESET_ALL}")
            
            if len(sorted_stats) > 20:
                remaining = len(sorted_stats) - 20
                print(f"{Fore.CYAN}... and {remaining} more objects{Style.RESET_ALL}")
        
        print(f"\n{Fore.GREEN}{'#'*70}{Style.RESET_ALL}\n")


def main():
    """Main entry point for zenith scanner."""
    init(autoreset=True)
    LAT, LON = 29.9792432, 31.134296090163016
    antipode_lat, antipode_lon = calculate_antipode_wgs84(LAT, LON)
    print(f"\n{Fore.CYAN}Antipode Calculation:{Style.RESET_ALL}")
    print(f"  Location: ({LAT:.6f}°, {LON:.6f}°)")
    print(f"  Antipode: ({antipode_lat:.6f}°, {antipode_lon:.6f}°)\n")
    config = ScanConfig(
        observer_lat=LAT,
        observer_lon=LON,
        sphinx_lat=29.9753,
        sphinx_lon=31.1376,
        sphinx_azimuth=90.0,     
        object_to_scan = {
            # Milky Way Satellites
            'Large Magellanic Cloud (LMC)': Star(ra_hours=5 + 23 / 60 + 34 / 3600, dec_degrees=-(69 + 45 / 60 + 24 / 3600)),
            'Small Magellanic Cloud (SMC)': Star(ra_hours=0 + 52 / 60 + 44.8 / 3600, dec_degrees=-(72 + 49 / 60 + 43 / 3600)),
            'Sagittarius dSph (SagDEG)': Star(ra_hours=18 + 55 / 60 + 19.5 / 3600, dec_degrees=-(30 + 32 / 60 + 43 / 3600)),
            'Fornax Dwarf': Star(ra_hours=2 + 39 / 60 + 59.3 / 3600, dec_degrees=-(34 + 26 / 60 + 57 / 3600)),
            'Sculptor Dwarf': Star(ra_hours=1 + 0 / 60 + 9.3 / 3600, dec_degrees=-(33 + 42 / 60 + 33 / 3600)),
            'Carina Dwarf': Star(ra_hours=6 + 41 / 60 + 36.7 / 3600, dec_degrees=-(50 + 57 / 60 + 58 / 3600)),
            'Ursa Minor Dwarf': Star(ra_hours=15 + 9 / 60 + 8.5 / 3600, dec_degrees=67 + 13 / 60 + 21 / 3600),
            'Draco Dwarf': Star(ra_hours=17 + 20 / 60 + 12.4 / 3600, dec_degrees=57 + 54 / 60 + 55 / 3600),
            'Leo I (Dwarf Galaxy)': Star(ra_hours=10 + 8 / 60 + 27.4 / 3600, dec_degrees=12 + 18 / 60 + 27 / 3600),
            'Leo II (Dwarf Galaxy)': Star(ra_hours=11 + 13 / 60 + 29.2 / 3600, dec_degrees=22 + 9 / 60 + 17 / 3600),
            'Sextans Dwarf Spheroidal': Star(ra_hours=10 + 13 / 60 + 2.9 / 3600, dec_degrees=-(1 + 36 / 60 + 53 / 3600)),
            'Ursa Major I Dwarf': Star(ra_hours=10 + 34 / 60 + 52.8 / 3600, dec_degrees=51 + 55 / 60 + 12 / 3600),
            'Ursa Major II Dwarf': Star(ra_hours=8 + 51 / 60 + 30.0 / 3600, dec_degrees=63 + 7 / 60 + 48 / 3600),
            'Triangulum II': Star(ra_hours=2 + 13 / 60 + 17.4 / 3600, dec_degrees=36 + 10 / 60 + 42.4 / 3600),
            'Willman 1': Star(ra_hours=10 + 49 / 60 + 22.3 / 3600, dec_degrees=51 + 3 / 60 + 3.6 / 3600),
            'Canes Venatici I': Star(ra_hours=13 + 28 / 60 + 3.5 / 3600, dec_degrees=33 + 33 / 60 + 21 / 3600),
            'Canes Venatici II': Star(ra_hours=12 + 57 / 60 + 10.0 / 3600, dec_degrees=34 + 19 / 60 + 15 / 3600),
            'Boötes I': Star(ra_hours=14 + 0 / 60 + 6.0 / 3600, dec_degrees=14 + 30 / 60 + 0 / 3600),
            'Crater II': Star(ra_hours=11 + 49 / 60 + 14.4 / 3600, dec_degrees=-(18 + 24 / 60 + 46.8 / 3600)),
            'Hercules (dwarf galaxy)': Star(ra_hours=16 + 31 / 60 + 2.0 / 3600, dec_degrees=12 + 47 / 60 + 30 / 3600),
            'Leo IV (dwarf galaxy)': Star(ra_hours=11 + 32 / 60 + 57.0 / 3600, dec_degrees=-(0 + 32 / 60 + 0 / 3600)),
            'Leo V (dwarf galaxy)': Star(ra_hours=11 + 31 / 60 + 9.6 / 3600, dec_degrees=2 + 13 / 60 + 12 / 3600),
            'Segue 1': Star(ra_hours=10 + 7 / 60 + 4.0 / 3600, dec_degrees=16 + 4 / 60 + 55 / 3600),
            'Reticulum II': Star(ra_hours=3 + 35 / 60 + 42.14 / 3600, dec_degrees=-(54 + 2 / 60 + 57.1 / 3600)),
            'Ursa Major III / UNIONS 1': Star(ra_hours=11 + 38 / 60 + 49.8 / 3600, dec_degrees=31 + 4 / 60 + 42 / 3600),
            'Aquarius III': Star(ra_hours=23 + 48 / 60 + 52.32 / 3600, dec_degrees=-(3 + 29 / 60 + 20.4 / 3600)),
            'Leo K': Star(ra_hours=10 + 46 / 60 + 14.4 / 3600, dec_degrees=11 + 59 / 60 + 24 / 3600),
            'Leo M': Star(ra_hours=10 + 34 / 60 + 28.8 / 3600, dec_degrees=14 + 19 / 60 + 48 / 3600),
            'Sextans II': Star(ra_hours=10 + 11 / 60 + 43.2 / 3600, dec_degrees=-(1 + 27 / 60 + 36 / 3600)),
            'Virgo III': Star(ra_hours=12 + 20 / 60 + 2.4 / 3600, dec_degrees=-(0 + 12 / 60 + 0 / 3600)),

            # Andromeda (M31) Satellites
            'M31 (Andromeda Galaxy)': Star(ra_hours=0 + 42 / 60 + 44.16 / 3600, dec_degrees=41 + 16 / 60 + 8.4 / 3600),
            'M32': Star(ra_hours=0 + 42 / 60 + 41.76 / 3600, dec_degrees=40 + 51 / 60 + 54.0 / 3600),
            'M110 (NGC 205)': Star(ra_hours=0 + 40 / 60 + 22.08 / 3600, dec_degrees=41 + 41 / 60 + 6.0 / 3600),
            'NGC 147': Star(ra_hours=0 + 33 / 60 + 12.0 / 3600, dec_degrees=48 + 30 / 60 + 32.4 / 3600),
            'NGC 185': Star(ra_hours=0 + 38 / 60 + 58.08 / 3600, dec_degrees=48 + 20 / 60 + 13.2 / 3600),
            'Andromeda I': Star(ra_hours=0 + 45 / 60 + 39.84 / 3600, dec_degrees=38 + 2 / 60 + 27.6 / 3600),
            'Andromeda II': Star(ra_hours=1 + 16 / 60 + 29.76 / 3600, dec_degrees=33 + 25 / 60 + 8.4 / 3600),
            'Andromeda III': Star(ra_hours=0 + 35 / 60 + 33.84 / 3600, dec_degrees=36 + 29 / 60 + 52.8 / 3600),
            'Andromeda V': Star(ra_hours=1 + 10 / 60 + 17.04 / 3600, dec_degrees=47 + 37 / 60 + 40.8 / 3600),
            'Andromeda VI (Pegasus Dwarf Spheroidal)': Star(ra_hours=23 + 51 / 60 + 46.3 / 3600, dec_degrees=24 + 34 / 60 + 57.0 / 3600),
            'Andromeda VII (Cassiopeia Dwarf)': Star(ra_hours=23 + 26 / 60 + 30.84 / 3600, dec_degrees=50 + 41 / 60 + 31.2 / 3600),
            'Andromeda IX': Star(ra_hours=0 + 52 / 60 + 53.04 / 3600, dec_degrees=43 + 11 / 60 + 56.4 / 3600),
            'Andromeda X': Star(ra_hours=1 + 6 / 60 + 34.8 / 3600, dec_degrees=44 + 48 / 60 + 14.4 / 3600),
            'Andromeda XI': Star(ra_hours=0 + 46 / 60 + 19.92 / 3600, dec_degrees=33 + 48 / 60 + 3.6 / 3600),
            'Andromeda XII': Star(ra_hours=0 + 47 / 60 + 27.12 / 3600, dec_degrees=34 + 22 / 60 + 30.0 / 3600),
            'Andromeda XIII': Star(ra_hours=0 + 51 / 60 + 51.12 / 3600, dec_degrees=33 + 0 / 60 + 14.4 / 3600),
            'Andromeda XIV': Star(ra_hours=0 + 41 / 60 + 35.04 / 3600, dec_degrees=29 + 14 / 60 + 42.0 / 3600),
            'Andromeda XV': Star(ra_hours=1 + 14 / 60 + 18.72 / 3600, dec_degrees=38 + 7 / 60 + 1.2 / 3600),
            'Andromeda XVI': Star(ra_hours=0 + 59 / 60 + 29.76 / 3600, dec_degrees=32 + 22 / 60 + 26.4 / 3600),
            'Andromeda XVII': Star(ra_hours=0 + 37 / 60 + 7.08 / 3600, dec_degrees=44 + 19 / 60 + 19.2 / 3600),
            'Andromeda XVIII': Star(ra_hours=0 + 2 / 60 + 14.16 / 3600, dec_degrees=45 + 5 / 60 + 20.4 / 3600),
            'Andromeda XIX': Star(ra_hours=0 + 19 / 60 + 32.16 / 3600, dec_degrees=35 + 2 / 60 + 38.4 / 3600),
            'Andromeda XX': Star(ra_hours=0 + 7 / 60 + 30.72 / 3600, dec_degrees=35 + 7 / 60 + 51.6 / 3600),
            'Andromeda XXI': Star(ra_hours=23 + 54 / 60 + 47.88 / 3600, dec_degrees=42 + 28 / 60 + 15.6 / 3600),
            'Andromeda XXII': Star(ra_hours=1 + 27 / 60 + 40.08 / 3600, dec_degrees=28 + 5 / 60 + 24.0 / 3600),
            'Andromeda XXIII': Star(ra_hours=1 + 29 / 60 + 21.84 / 3600, dec_degrees=38 + 43 / 60 + 8.4 / 3600),
            'Andromeda XXIV': Star(ra_hours=0 + 37 / 60 + 27.12 / 3600, dec_degrees=46 + 29 / 60 + 38.4 / 3600),
            'Andromeda XXV': Star(ra_hours=0 + 30 / 60 + 8.88 / 3600, dec_degrees=46 + 51 / 60 + 7.2 / 3600),
            'Andromeda XXVI': Star(ra_hours=23 + 51 / 60 + 19.92 / 3600, dec_degrees=47 + 54 / 60 + 50.4 / 3600),
            'Andromeda XXVII': Star(ra_hours=0 + 37 / 60 + 27.12 / 3600, dec_degrees=45 + 23 / 60 + 13.2 / 3600),
            'Andromeda XXVIII': Star(ra_hours=0 + 41 / 60 + 36.96 / 3600, dec_degrees=36 + 42 / 60 + 14.4 / 3600),
            'Andromeda XXIX': Star(ra_hours=23 + 58 / 60 + 55.68 / 3600, dec_degrees=30 + 45 / 60 + 21.6 / 3600),
            'Andromeda XXX': Star(ra_hours=1 + 0 / 60 + 18.0 / 3600, dec_degrees=38 + 4 / 60 + 8.4 / 3600),
            'Andromeda XXXI (Lacerta I)': Star(ra_hours=22 + 49 / 60 + 49.0 / 3600, dec_degrees=41 + 16 / 60 + 37.2 / 3600),
            'Andromeda XXXII (Cassiopeia III)': Star(ra_hours=23 + 29 / 60 + 59.0 / 3600, dec_degrees=49 + 37 / 60 + 58.8 / 3600),
            'Andromeda XXXIII (Perseus I)': Star(ra_hours=2 + 10 / 60 + 9.1 / 3600, dec_degrees=41 + 51 / 60 + 10.8 / 3600),
            'Andromeda XXXIV (Pegasus V)': Star(ra_hours=23 + 18 / 60 + 27.89 / 3600, dec_degrees=33 + 21 / 60 + 35.61 / 3600),
            'Pegasus VII': Star(ra_hours=23 + 1 / 60 + 49.3 / 3600, dec_degrees=32 + 5 / 60 + 52 / 3600),
            'Andromeda XXXV': Star(ra_hours=0 + 26 / 60 + 38.60 / 3600, dec_degrees=40 + 6 / 60 + 29.3 / 3600),

            # Triangulum Galaxy (M33) and Satellites
            'M33 (Triangulum Galaxy)': Star(ra_hours=1 + 33 / 60 + 50.9 / 3600, dec_degrees=30 + 39 / 60 + 37 / 3600),
            'Triangulum IV': Star(ra_hours=1 + 28 / 60 + 38.93 / 3600, dec_degrees=30 + 59 / 60 + 3.6 / 3600),
            'Pisces VII': Star(ra_hours=1 + 21 / 60 + 40.6 / 3600, dec_degrees=26 + 23 / 60 + 28 / 3600),
            'Pisces Dwarf (LGS 3)': Star(ra_hours=1 + 3 / 60 + 55 / 3600, dec_degrees=21 + 53 / 60 + 6 / 3600),

            # M83 (Southern Pinwheel Galaxy) and Satellites
            'M83 (Southern Pinwheel Galaxy)': Star(ra_hours=13 + 37 / 60 + 0.919 / 3600, dec_degrees=-(29 + 51 / 60 + 56.74 / 3600)),
            'NGC 5264 (M83 Satellite)': Star(ra_hours=13 + 41 / 60 + 36.683 / 3600, dec_degrees=-(29 + 54 / 60 + 47.25 / 3600)),
            'PGC 47885 (M83-dE1)': Star(ra_hours=13 + 40 / 60 + 18.0 / 3600, dec_degrees=-(30 + 7 / 60 + 3.0 / 3600)),
            'PGC 48111 (M83-dE2)': Star(ra_hours=13 + 42 / 60 + 39.4 / 3600, dec_degrees=-(28 + 2 / 60 + 42.0 / 3600)),
            'UGCA 365 (M83 Satellite)': Star(ra_hours=13 + 43 / 60 + 48.0 / 3600, dec_degrees=-(29 + 14 / 60 + 6.0 / 3600)),
            'dw1341-29 (M83 Satellite)': Star(ra_hours=13 + 44 / 60 + 32.6 / 3600, dec_degrees=-(29 + 27 / 60 + 27.0 / 3600)),
            'KK 208 (M83 Stream/Dwarf)': Star(ra_hours=13 + 46 / 60 + 30.0 / 3600, dec_degrees=-(28 + 59 / 60 + 0.0 / 3600)),

            # Other Nearby Dwarf Galaxies
            'NGC 3109': Star(ra_hours=10 + 3 / 60 + 6.88 / 3600, dec_degrees=-(26 + 9 / 60 + 34.5 / 3600)),
            'Sextans A (DDO 75)': Star(ra_hours=10 + 11 / 60 + 0.8 / 3600, dec_degrees=-(4 + 41 / 60 + 34.2 / 3600)),
            'Sextans B (DDO 70)': Star(ra_hours=10 + 0 / 60 + 0.1 / 3600, dec_degrees=5 + 19 / 60 + 56 / 3600),
            'Antlia Dwarf': Star(ra_hours=10 + 4 / 60 + 3.9 / 3600, dec_degrees=-(27 + 19 / 60 + 55 / 3600)),
            'Leo P': Star(ra_hours=10 + 21 / 60 + 45.12 / 3600, dec_degrees=18 + 5 / 60 + 16.89 / 3600),
            'IC 10': Star(ra_hours=0 + 20 / 60 + 17.29 / 3600, dec_degrees=59 + 18 / 60 + 13.87 / 3600),
            'WLM (DDO 221)': Star(ra_hours=0 + 1 / 60 + 58.1 / 3600, dec_degrees=-(15 + 27 / 60 + 39 / 3600)),
            'IC 1613 (DDO 8)': Star(ra_hours=1 + 4 / 60 + 47.8 / 3600, dec_degrees=2 + 7 / 60 + 4 / 3600),
            'Phoenix Dwarf': Star(ra_hours=1 + 51 / 60 + 6.3 / 3600, dec_degrees=-(44 + 26 / 60 + 41 / 3600)),
            'NGC 6822 (Barnard\'s Galaxy)': Star(ra_hours=19 + 44 / 60 + 57.7 / 3600, dec_degrees=-(14 + 48 / 60 + 12 / 3600)),
            'Sagittarius dIrr (SagDIG)': Star(ra_hours=19 + 29 / 60 + 59.0 / 3600, dec_degrees=-(17 + 40 / 60 + 41 / 3600)),
            'Pegasus dIrr (DDO 216)': Star(ra_hours=23 + 28 / 60 + 36.2 / 3600, dec_degrees=14 + 44 / 60 + 35 / 3600),
            'Aquarius Dwarf (DDO 210)': Star(ra_hours=20 + 46 / 60 + 51.8 / 3600, dec_degrees=-(12 + 50 / 60 + 53 / 3600)),
            'Cetus Dwarf': Star(ra_hours=0 + 26 / 60 + 11.0 / 3600, dec_degrees=-(11 + 2 / 60 + 40 / 3600)),
            'Tucana Dwarf': Star(ra_hours=22 + 41 / 60 + 49.0 / 3600, dec_degrees=-(64 + 25 / 60 + 12 / 3600)),
            'IC 5152': Star(ra_hours=22 + 2 / 60 + 41.52 / 3600, dec_degrees=-(51 + 17 / 60 + 47.2 / 3600)),
        },
        coarse_step_hours=1,
        fine_step_minutes=1,
        coarse_angle_tolerance=Angle(degrees=1.0),
        fine_angle_tolerance=Angle(degrees=0.1),
    )
    START_YEAR, END_YEAR = 1970, 2027
    try:
        scanner = ZenithScanner(config)
        scanner.run_scan(START_YEAR, END_YEAR)
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}[INTERRUPT] Scan terminated by user{Style.RESET_ALL}")
        sys.exit(0)
    except Exception as e:
        print(f"\n{Fore.RED}[FATAL] Unexpected error: {e}{Style.RESET_ALL}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()