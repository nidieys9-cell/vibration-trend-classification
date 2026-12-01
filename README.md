[![make.fun · vibration-trend-classification](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nidieys9-cell/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nidieys9-cell/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deterministic vibration-series classifier for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08` (classify a
vibration series and estimate when its baseline changed).

## What it does

`main.py` (Python 3, standard library only, no network) reads one JSON line
per case from the `.in` files in `MAKEFUN_INPUT_DIR` (default `/input`) —
`timestamps` and `values`, equal-length arrays — and writes one JSON line
with `label` and `onset_time` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For a change, `onset_time` estimates when the baseline
first departed; otherwise it is `null`.

## How it works

The series is cleaned of inactive floor readings and isolated glitches,
smoothed with running medians, and scanned for level/trend changes.
Candidate onsets are refined with shape-family fits (linear / accelerating /
two-stage rises, steps with ramps, spike-and-recovery profiles), and the
brief's confirmation rules (minimum active readings, spans, and the
insufficient-data rules A/B/C) decide the final label. The classifier is
fully deterministic: the same input always produces the same output bytes.
