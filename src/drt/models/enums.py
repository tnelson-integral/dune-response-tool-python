"""Enumerations for the Dune Response Tool."""

from enum import Enum


class ScenarioType(str, Enum):
    HINDCAST = "hindcast"
    FORECAST = "forecast"


class Region(str, Enum):
    ATLANTIC = "Atlantic"
    GULF_OF_MEXICO = "GulfOfMexico"
    PACIFIC = "Pacific"
