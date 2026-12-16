# Matched CUDA results

A start counts in the table when both timing repetitions pass the common target. Status counts below include every timing repetition.

| Method | 64 | 128 | 256 | 512 | 2048 | All starts |
| --- | --- | --- | --- | --- | --- | --- |
| R-DYS | 0 | 2 | 0 | 0 | 0 | 2/15 |
| R-AA-DYS | 1 | 3 | 3 | 1 | 0 | 8/15 |
| ManPG-Ada | 3 | 2 | 1 | 1 | 0 | 7/15 |
| SOC | 3 | 3 | 2 | 1 | 1 | 10/15 |

| Method | iteration_cap | pass | solver_stop | stalled | Starts with mixed repeats |
| --- | --- | --- | --- | --- | --- |
| R-DYS | 18 | 4 | 6 | 2 | 0 |
| R-AA-DYS | 12 | 16 | 2 | 0 | 0 |
| ManPG-Ada | 16 | 14 | 0 | 0 | 0 |
| SOC | 10 | 20 | 0 | 0 | 0 |

## Paired time and inner work

Each comparison uses seed–repeat pairs where both tangent solvers passed. Ratios divide plain DYS by Anderson–DYS within a pair. We take the median within each start and then over starts; a ratio above one favors Anderson. Counts and medians are conditional on these matched passes.

| Grid | Matched starts | Matched trials | Time ratio | Outer-update ratio | Inner-round ratio | H application ratio | Polar ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 0 | 0 | — | — | — | — | — |
| 128 | 2 | 4 | 0.618 | 1.1 | 1.66 | 1.63 | 1.1 |
| 256 | 0 | 0 | — | — | — | — | — |
| 512 | 0 | 0 | — | — | — | — | — |
| 2048 | 0 | 0 | — | — | — | — | — |
| All | 2 | 4 | 0.618 | 1.1 | 1.66 | 1.63 | 1.1 |

## Endpoints and cost by grid

These medians include unsuccessful runs. Elapsed seconds describe cost to the recorded exit. The seconds-to-target column uses successful runs only.

| Grid | Method | Passes | Seconds to target | Seconds to exit | Outer updates | Inner rounds | H calls | Polar calls | Inner cap hits | AA accepts | Final energy | Final stationarity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | R-DYS | 0 | — | 1.3842 | 2000 | 16869 | 18869 | 2000 | 0 | 0 | 1.4243 | 0.0031246 |
| 64 | R-AA-DYS | 2 | 0.42408 | 1.7866 | 2000 | 10017 | 12017 | 2000 | 0 | 6017 | 1.4242 | 0.0014331 |
| 64 | ManPG-Ada | 6 | 0.15547 | 0.15547 | 300 | — | 300 | 391 | — | — | 1.4241 | 0.0008884 |
| 64 | SOC | 6 | 0.38366 | 0.38366 | 750 | — | 0 | 750 | — | — | 1.4242 | 0.00093273 |
| 128 | R-DYS | 4 | 0.50426 | 0.58209 | 443 | 9789 | 10232 | 442 | 0 | 0 | 1.8851 | 0.00096966 |
| 128 | R-AA-DYS | 6 | 0.98461 | 0.98461 | 425 | 5737 | 6212 | 425 | 0 | 4782 | 1.885 | 0.00095347 |
| 128 | ManPG-Ada | 4 | 0.91345 | 1.0789 | 1775 | — | 1775 | 2768 | — | — | 1.885 | 0.00094981 |
| 128 | SOC | 6 | 0.46367 | 0.46367 | 775 | — | 0 | 775 | — | — | 1.8849 | 0.00094468 |
| 256 | R-DYS | 0 | — | 4.0088 | 1101 | 24781 | 26781 | 1100 | 12 | 0 | 2.4894 | 0.0017758 |
| 256 | R-AA-DYS | 6 | 1.686 | 1.686 | 425 | 6388 | 6813 | 437 | 0 | 5525 | 2.4894 | 0.00096098 |
| 256 | ManPG-Ada | 2 | 0.33266 | 1.2848 | 2000 | — | 2000 | 3047 | — | — | 2.4896 | 0.0014819 |
| 256 | SOC | 4 | 0.75288 | 0.96042 | 1575 | — | 0 | 1575 | — | — | 2.4894 | 0.00099625 |
| 512 | R-DYS | 0 | — | 4.7906 | 2000 | 28413 | 30413 | 2000 | 24 | 0 | 3.2869 | 0.028158 |
| 512 | R-AA-DYS | 2 | 3.0279 | 3.7457 | 1200 | 14087 | 14887 | 1203 | 12 | 12183 | 3.2859 | 0.0015254 |
| 512 | ManPG-Ada | 2 | 0.99097 | 1.433 | 2000 | — | 2000 | 3150 | — | — | 3.2865 | 0.003635 |
| 512 | SOC | 2 | 0.15827 | 1.0129 | 2000 | — | 0 | 2000 | — | — | 3.2858 | 0.0015389 |
| 2048 | R-DYS | 0 | — | 7.502 | 2000 | 41397 | 43397 | 2000 | 213 | 0 | 5.7312 | 0.060579 |
| 2048 | R-AA-DYS | 0 | — | 10.293 | 2000 | 22730 | 24730 | 2003 | 67 | 17396 | 5.7307 | 0.057751 |
| 2048 | ManPG-Ada | 0 | — | 1.6584 | 2000 | — | 2000 | 3180 | — | — | 7.9055 | 1.4654 |
| 2048 | SOC | 2 | 0.66809 | 1.2434 | 2000 | — | 0 | 2000 | — | — | 5.7221 | 0.04408 |

