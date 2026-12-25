"""Build the C++20 geometry extension."""

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[Pybind11Extension("scientific_mesh._native", ["cpp/bindings.cpp"], cxx_std=20)])
