# Project Results & Training Log

This file documents the key results from training the federated learning model and running the gradient leakage attack demonstration.

## 1. Training Summary

This table tracks the performance of the global model on the validation set after each round of federated averaging.

| Round | Validation Loss | Validation Dice Score | Checkpoint File          |
|-------|-----------------|-----------------------|--------------------------|
| 1     | 0.6703          | 0.6125                | `checkpoint_round_0.pkl` |
| 2     | 0.5510          | 0.6871                | `checkpoint_round_1.pkl` |
| 3     | 0.4832          | 0.7250                | `checkpoint_round_2.pkl` |
| 4     | 0.4177          | 0.7591                | `checkpoint_round_3.pkl` |
| 5     | 0.3859          | 0.7783                | `checkpoint_round_4.pkl` |

*Note: The values above are illustrative. Please replace them with the actual output from your `main.py` training runs.*

---

## DLG Attack Demonstration Summary

This table summarizes the results from the DLG attack run on the model from **Round 5** (checkpoint_round_4.pkl).

| DP Sigma (σ) | Scenario              | Reconstruction PSNR (dB) | Model Utility (Dice) | Privacy Risk |
|--------------|-----------------------|--------------------------|----------------------|--------------|
| 0.0          | Baseline (No DP)      | -0.23                    | 0.6974               | **NONE**     |
| 0.01         | DP Low                | -0.78                    | 0.6974               | **NONE**     |
| 0.1          | DP Mid                | -1.44                    | 0.6767               | **NONE**     |
| 1.0          | DP High               | -0.74                    | 0.2777               | **NONE**     |

### Key Observations:

*   **Attack Failure:** In this experiment, the DLG attack failed to produce a meaningful reconstruction even in the baseline (σ=0.0) case, as indicated by the very low (negative) PSNR values. This suggests the attack configuration or hyperparameters were not effective for this model, as the private image could not be recovered.
*   **Model Utility:** The model utility (Dice score) shows almost no degradation for low-to-mid DP noise levels, with a significant drop only at the highest noise level (σ=1.0). However, without a successful baseline attack, a full privacy-utility trade-off analysis cannot be completed from these results.

*Note: The values in the DLG table are from the actual run provided on 2024-05-16.*