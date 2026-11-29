[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/yuyan5319-crypto/makefun-u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/yuyan5319-crypto/makefun-u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classifier

Classifies an irregularly sampled vibration series and estimates when its
baseline changed. Entry for the make.fun bounty "Vibration Trend
Classification and Onset Estimation".

## Usage

```sh
python3 main.py
```

`main.py` reads one UTF-8 JSON line (`{"timestamps": [...], "values": [...]}`)
from each `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one
UTF-8 JSON line (`{"label": ..., "onset_time": ...}`) to the matching `.out`
file in `MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3.13, standard
library only, no dependencies.

## Labels

- `sustained_rise` — the baseline keeps rising through the end.
- `step_stable` — the baseline moves to a persistent higher plateau.
- `spike_recovery` — a genuine multi-reading, multi-day elevation that
  peaks and then recovers toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged.
- `insufficient_data` — fewer than 15 active readings, an active span under
  14 days, or a clear departure with only 2–5 elevated readings at the very
  end (Rules A, B, C).

## Method

All work happens in log10 amplitude, so nothing depends on the absolute
scale of the series:

1. **Inactive floor removal.** Inactive periods log a much lower floor
   level, separated from the active level by a clear gap in the sorted log
   values; those readings are excluded from level estimation (but still
   count for Rules A/B).
2. **Glitch removal.** Isolated single readings that disagree with the
   medians on both sides are dropped.
3. **Binned upper levels.** Cleaned active readings are grouped into
   3-day bins and the 75th percentile per bin tracks the upper operating
   level, immune to floor contamination, daily/weekly cycles and stray
   low readings.
4. **Spike** — one episode of bins elevated well above baseline that later
   returns toward it; a brief restart transient (few elevated readings,
   short elevation) does not count.
5. **Step vs rise** — a constant-then-constant split of the bin levels; a
   flat post segment is a step, a post segment that keeps climbing is a
   sustained rise.
6. **Rule C** — a tail departure of 2–5 elevated readings whose
   midpoint-to-end distance is under 7 days is `insufficient_data`; a
   restart transient, a return to an earlier high regime, or a lone glitch
   does not trigger it.
7. **Onsets** are refined on the raw cleaned readings: a least-squares
   split for steps, a walk back to the baseline departure for spikes, and
   for rises an envelope-threshold crossing, corrected by a line fit when
   the rise is slow and gradual.

Confirmed changes are gated on at least 6 pre-onset readings spanning 10
days and at least 7 post-onset readings spanning 14 days.

## Results

- Public dev examples: **8/8 pass** with the kit's official scorer
  (score 100).
- 17/18 self-made synthetic cases pass (Rules A/B/C, step across a gap,
  ramp step, two-stage/linear rises, spike, restart transient, weekly
  cycle, glitches, 30,000-reading series in ~0.3 s, 3,650-day series).
- Deterministic: repeated runs produce identical output bytes.
