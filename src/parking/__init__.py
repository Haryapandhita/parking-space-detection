"""Smart Parking Availability Detector (ITAI 1378 final project)."""
from .config import Config, EMPTY, OCCUPIED
from .detector import ParkingDetector, ParkingResult, CarCounterBaseline

__all__ = ["Config", "EMPTY", "OCCUPIED", "ParkingDetector", "ParkingResult", "CarCounterBaseline"]
