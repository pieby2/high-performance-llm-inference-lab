# Measured Colab results

These CSVs are manually transcribed summary rows from the two executed Colab notebooks, not raw request traces. Original study: 30 configurations, 24 timed requests each, 720 successful requests. Precision comparison: concurrency 4, batch cap 4. Cache and batching comparisons use the long-prompt workload at concurrency 8, FP16. Peak memory is PyTorch allocated memory, not total device occupancy. Quality is a 16-item sanity check, not standardized evaluation.

V2 short FP16 study: NVIDIA T4, 12 requests per configuration, one trial. Four configurations completed successfully. These are exploratory measurements; neither repeated trials nor production GPU serving are validated here.

Notebook source: colab_benchmark.ipynb and Inference_Lab_v2.ipynb. Re-execute and retain raw outputs to independently reproduce the results.
