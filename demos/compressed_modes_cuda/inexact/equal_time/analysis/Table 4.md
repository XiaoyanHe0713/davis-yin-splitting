# Table 4 under a 15-second deadline

Rerun on a Colab Tesla T4 in double precision. All 25 starting frames match the original byte for byte. Six methods, five grids, five starts per grid and two repetitions gave 300 trials.

## Successful starts

| Method | 64 | 128 | 256 | 512 | 2,048 | Total / 25 | Original / 25 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual DYS | 0 | 4 | 3 | 0 | 0 | 7 | 7 | 0 |
| Residual DYS + AA | 2 | 5 | 5 | 4 | 0 | 16 | 15 | +1 |
| Certified DYS | 5 | 5 | 5 | 4 | 2 | 21 | 21 | 0 |
| Certified DYS + AA | 5 | 5 | 5 | 5 | 2 | 22 | 22 | 0 |
| ManPG-Ada | 5 | 5 | 5 | 4 | 2 | 21 | 12 | +9 |
| SOC | 5 | 5 | 5 | 5 | 2 | 22 | 18 | +4 |

Both repetitions must meet all three targets within 15.000 seconds. Each method uses the same starts and the same budgets. The original column uses the earlier runs with both an attempt cap and a time cap.

## How much did the attempt cap matter?

| Method | Original | New by 2,000 | Continued | Extra successes | New by 15 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual DYS | 7 | 7 | 17 | 0 | 7 |
| Residual DYS + AA | 15 | 15 | 9 | 1 | 16 |
| Certified DYS | 21 | 21 | 0 | 0 | 21 |
| Certified DYS + AA | 22 | 22 | 0 | 0 | 22 |
| ManPG-Ada | 12 | 12 | 13 | 9 | 21 |
| SOC | 18 | 18 | 7 | 4 | 22 |

All methods still running at attempt 2,000 had a scheduled check there. The third column counts starts that met all three accuracy targets by then and within 15 seconds in both repetitions. Continued counts starts with at least one repetition beyond 2,000. Extra successes are starts that passed only after that point.

Restricting the new run to its first 2,000 attempts reproduces 150 of 150 original method–start decisions. Of 300 individual trials, 92 went beyond 2,000 attempts.

## Which method finished first on the same starts?

| Method A | Method B | Shared successes | A faster | B faster | Median time A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| SOC | Certified DYS + AA | The same 22 | 17 | 5 | 0.48 |
| ManPG-Ada | Certified DYS | The same 21 | 9 | 12 | 1.01 |

We compare only starts on which both methods succeeded twice. We divide A's time by B's in each repetition, take the median within that start and then the median across starts. The faster method has the lower time to the recorded passing check. A ratio below one favors A.

## Recorded successes by time

| Method | 1 s | 1.5 s | 2 s | 5 s | 10 s | 15 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual DYS | 3 | 4 | 4 | 5 | 7 | 7 |
| Residual DYS + AA | 4 | 6 | 10 | 12 | 15 | 16 |
| Certified DYS | 11 | 12 | 14 | 16 | 21 | 21 |
| Certified DYS + AA | 10 | 14 | 16 | 20 | 22 | 22 |
| ManPG-Ada | 10 | 12 | 14 | 16 | 20 | 21 |
| SOC | 16 | 18 | 18 | 21 | 22 | 22 |

The shorter deadlines use observed check times. A first passing check can occur after the mathematical target has already been met.

## Verification

Of 300 runs, 218 met all targets on time, 20 stalled and 62 timed out. No qualifying endpoint arrived late. The two repetitions agreed on 150 of 150 success decisions. The longest recorded duration was 15.222 s, including completion of the last attempt and its check.

The driver retains the last accepted frame if an inner solve fails. The exit check tests that frame against the original targets. As a sensitivity check, dropping all such successful exits gives 19 certified DYS successes and 20 certified DYS + AA successes out of 25.

The [trial audit](local_verification.txt) verifies the GPU results independently on CPU. See [all exits](status.csv), [every start](by_start.csv), [individual trials beyond 2,000](beyond_2000_trials.csv), [paired timings on shared successes](paired_times.csv) and the [LaTeX table](table4.tex).

## Experimental conditions

The 15 s budget includes solver setup, accepted and failed attempts, transfers, synchronization, and common checks. The timer excludes compilation, warm-up, writing final frames and independent CPU verification. A noninterruptible operation can finish late. Raw elapsed times remain unchanged.

We kept the 2,048-round limit inside each tangent DYS solve, the placement of feasibility and stationarity checks at the start, every 25 outer attempts and at exit, and the original plateau and solver-stop rules. Order rotates over starts and reverses for the second repetition. The three targets are stationarity at most 0.001, orthogonality error at most 1e-9, and energy at most 1.05 times the best reference energy on that grid.

[Colab notebook](https://colab.research.google.com/drive/1wF2-DA534wCpnPRcK_MV1V0nxdw9gITc) · [Notebook file](../Table%204%20-%20Equal%2015%20seconds.ipynb) · [Raw downloaded evidence](../table4_equal_15s.zip)
