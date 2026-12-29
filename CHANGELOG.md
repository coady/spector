# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased
### Changed
* Python >=3.12 required
* Ufuncs return vectors
* Mapping scalars and copies optimized

### Removed
* `keys` and `values`
* explicit `length_hint`

### Deprecated
* `minimum` and `maximum` replaced with ufuncs

## [1.7](https://pypi.org/project/spector/1.7/) - 2026-07-20
### Changed
* Python >=3.11 required
* Stable ABI builds
* Copy, conversion, and operators optimized
* `map` and `filter` return keys and values
* Subscript selection returns values

### Added
* `toarrays` method

### Deprecated
* `keys` replaced with `toarrays` or iteration
* `values` replaced with `np.array`

## [1.6.1](https://pypi.org/project/spector/1.6.1/) - 2025-10-27
### Added
* Python 3.14 wheels

## [1.6](https://pypi.org/project/spector/1.6/) - 2025-06-20
### Changed
* Python >=3.10 required
* Cython >=3.1 supported

## [1.5](https://pypi.org/project/spector/1.5/) - 2024-06-16
### Changed
* Numpy >=2 supported

## [1.4](https://pypi.org/project/spector/1.4/) - 2023-10-05
### Changed
* Python >=3.9 required
* Cython >=3 required

## [1.3](https://pypi.org/project/spector/1.3/) - 2022-09-14
### Changed
* Python 3.11 wheels
* Cython updates

## [1.2](https://pypi.org/project/spector/1.2/) - 2021-09-12
* Python >=3.7 required

## [1.1](https://pypi.org/project/spector/1.1/) - 2020-11-04
* Python >=3.6 required
* Read-only views supported
* Optimized intersection count

## [1.0](https://pypi.org/project/spector/1.0/) - 2019-12-13
* Optimized set intersection

## [0.2](https://pypi.org/project/spector/0.2/) - 2019-08-19
* Numerous optimizations
* Intersection count
* Increased parallelism
