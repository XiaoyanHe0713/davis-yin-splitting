# Davis–Yin three-operator splitting

**Xiaoyan He · MA 574 Numerical Optimization**

[Read the report (PDF)](report/davis-yin-splitting.pdf) · [LaTeX source](report/report.tex) · [Reproduction guide](REPRODUCING.md)

How much work can we save by splitting an optimization problem into two proximal steps and a gradient step? This project works through the convergence proof in [Davis and Yin's paper](https://arxiv.org/abs/1504.01032) using course material, then studies that question in three settings.

![Source photograph, target palette and the result of optimal transport color transfer](demos/transport_cuda/color_transfer_preview.png)

*Color transfer in Section 5. The transport plan changes the astronaut's colors while keeping each pixel in place.*

## Experiments

| Report | Question and finding | Code and results |
|---|---|---|
| §4 · Anderson acceleration | When do fewer iterations offset the cost of fitting the weights? With the tighter step-size bound, acceleration sped up correlation calibration by 2.86–3.04× across three seeds. | [Image deblurring](demos/anderson_tv/) · [Calibration](demos/anderson_risk/) · [Timings](report/experiment-audit/comparison.csv) |
| §5 · Optimal transport on CUDA | DYS and matched Douglas–Rachford had similar timings on quadratic transport. Adding a graph penalty let DYS keep both projections and change only the gradient. | [Quadratic model](demos/transport_cuda/Color%20transport%20on%20CUDA.ipynb) · [Graph model](demos/transport_cuda/Graph%20color%20transfer%20on%20CUDA.ipynb) · [Results](demos/transport_cuda/graph_cuda_results/certified_comparison.csv) |
| §6 · Compressed modes | When should a tangent-space solve stop? The certified rules matched the success counts of ManPG-Ada and SOC under the same 15-second budget. The comparison includes stalled runs. | [Method](demos/compressed_modes_cuda/inexact/theory.md) · [CUDA notebook](demos/compressed_modes_cuda/inexact/equal_time/Table%204%20-%20Equal%2015%20seconds.ipynb) · [Table 4](demos/compressed_modes_cuda/inexact/equal_time/analysis/Table%204.md) |

Sections 1–3 cover the original paper and the course-based proof. Sections 4–6 present the project experiments. The last page describes how AI was used.

## Reproduce the report

From the repository root, with Tectonic installed, run

~~~sh
cd report
tectonic report.tex
~~~

This creates `report/report.pdf`. The [reproduction guide](REPRODUCING.md) maps each table and figure to its code and saved data, including instructions for the CPU checks and Colab runs.
