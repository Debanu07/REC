# Architecture 1 - Fixed Window REC

Baseline system for REC-based structured data compression using fixed-size windows.

Pipeline:

```text
CSV/JSON
-> Fixed Window Splitter
-> MLP-VAE
-> REC Rejection Sampling
-> Decoder
-> Evaluation
```

This architecture is the stability baseline for the comparative study.

