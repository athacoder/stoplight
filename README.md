# Stoplight

Reads the log of an A/B test and says what may be done today: ship, stop, or keep going.

It handles two common ways a test misleads. People look at the result every day and stop when it
looks good, which makes luck look like an effect. And the two groups often share something, such as
drivers or stock, so helping one group hurts the other and the gap looks bigger than it is.

## Results

All numbers come from `stoplight study` (50 seconds). The city is simulated, so the true effect is known.

**Looking every day.** 1,600 tests of a change that does nothing, 28 days each. The textbook
interval called an effect in 25.3% of them. The one used here did so in 1.1%.

**Sharing drivers.** The same change, in cities with 100 riders an hour. Extra bookings per 100 riders:

| Drivers | True effect | Usual test | Switchback |
|---|---|---|---|
| 150 | +5.0 | +5.6 | +5.0 |
| 50 | +3.5 | +5.2 | +3.5 |
| 20 | +1.6 | +4.1 | +1.7 |

A switchback turns the change on and off for the whole city, in blocks of six hours. Its interval
held the true effect on all 28 days in 98% to 99% of tests. The usual test's did so in 42% at best.
The switchback log also shows fewer free drivers while the change is on, which is direct evidence
that riders affect each other. It was found in at least 99.7% of tests.

**The cost.** The switchback takes two to three times as long: 7 days against 3 for the middle case.
For the smallest change tried, it missed the effect in 13% of tests.

**Real customers.** In a 2008 email trial, 21,306 people got no email. Splitting them at random into
two equal groups and checking 14 times fooled the textbook interval in 23.2% of splits (visits) and
the safe one in 0.9%. Correcting for past spending removed only 0.05% of the noise, so it was no help.

## Try it

```
python -m venv .venv
.venv/Scripts/pip install -e .[dev]
.venv/Scripts/stoplight check test.csv --planned 20000
.venv/Scripts/stoplight check rides.parquet --planned 56 --block-hours 6 --skip-hours 1.5
npm --prefix web install && npm --prefix web run build
.venv/Scripts/stoplight serve            # http://127.0.0.1:8805
```

The log needs `time`, `treated` (0 or 1) and `outcome`. Optional: `unit`, `before` (the same measure
from before the test) and `supply` (free drivers, stock left). The exit code is 0 for green, 1 for
red and 2 for keep going, so a pipeline can act on it.

`study` uses the email trial if `data/hillstrom.csv` exists. It is the
[MineThatData challenge file](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv),
not included here because its licence is not stated.

## How it works

- **Intervals you may read any day** (`infer.py`). For many units, an asymptotic confidence sequence
  (Waudby-Smith et al., [2103.06476](https://arxiv.org/abs/2103.06476)). A switchback has few, noisy
  blocks, so it uses an exact version built on the t statistic instead.
- **Group sizes.** Before trusting any result, a second sequential check asks whether the split is the
  planned one. If rows went missing from one group, the light is red however good the result looks.
- **The switchback** (`designs.py`). Blocks come in pairs, one on and one off in random order. The
  start of each block is left out, because drivers are still busy with the last block's rides. Blocks
  count by their traffic and are compared with the usual level for that time of day.

## What went wrong on the way

- Counting quiet nights as much as evenings gave a wrong effect, since drivers only run short when it is busy.
- Splitting the city into waves of riders looked cleverer than a switchback. It was still 25% to 30% off, so I removed it.

## Limits

- The city is a model: one zone, one kind of ride, riders who do not come back later.
- The exact interval assumes pair differences are close to normal and independent.
- A switchback cannot show effects that take weeks to build up.
- Arrival order is not in the email data, so it is shuffled.

Closest published work: [Johari et al.](https://arxiv.org/abs/2002.05670) on interference in
two-sided markets, and [design of switchbacks with carryover](https://arxiv.org/abs/2009.00148). I
found no paper that combines a switchback with intervals safe to read daily, but my search was short.

## Tests

`pytest -n 7` runs 27 tests. One checks the exact interval against numerical integration. Others
confirm that the textbook interval fails under daily looks and that the usual test overstates.
