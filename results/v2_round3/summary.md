| Run | Backbone | Size | Frozen | Replay | KD | EWC | Logit adj. | Avg accuracy (%) | Avg forgetting (points) | Balanced acc (%) | Macro F1 (%) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| improved_noewc_convnext_tiny_384_seed0 | convnext_tiny | 384 |  | yes | yes |  |  | 66.1 | 20.0 | 60.6 | 53.8 | 78.9 |
| improved_noewc_convnext_tiny_seed1 | convnext_tiny | 224 |  | yes | yes |  |  | 61.3 | 24.2 | 55.9 | 49.4 | 28.5 |
| improved_noewc_convnext_tiny_seed2 | convnext_tiny | 224 |  | yes | yes |  |  | 61.4 | 24.6 | 56.7 | 50.5 | 28.5 |
| improved_noewc_dinov2_vitb14_full_seed0 | dinov2_vitb14 | 224 |  | yes | yes |  |  | 63.2 | 23.5 | 59.2 | 54.4 | 66.8 |
| improved_noewc_dinov2_vitb14_last4_seed0 | dinov2_vitb14 | 224 |  | yes | yes |  |  | 63.0 | 20.2 | 59.0 | 53.5 | 45.0 |
| improved_la_convnext_tiny_384_seed0 | convnext_tiny | 384 |  | yes | yes |  | yes | 67.7 | 16.1 | 60.1 | 52.0 | 79.0 |
| improved_la_convnext_tiny_seed0 | convnext_tiny | 224 |  | yes | yes |  | yes | 65.7 | 16.3 | 60.3 | 51.6 | 28.5 |
| frozen_ncm_densenet201_seed0 | densenet201 | 224 | yes |  |  |  |  | 36.8 | 22.7 | 40.1 | 28.6 | 0.0 |
| frozen_head_densenet201_seed0 | densenet201 | 224 | yes | yes |  |  |  | 50.7 | 20.2 | 51.5 | 40.7 | 0.8 |
| frozen_joint_densenet201_seed0 | densenet201 | 224 | yes |  |  |  |  | 52.4 | - | 52.2 | 43.6 | 0.1 |

Avg accuracy: mean test accuracy over the 4 tasks after the last task.
Avg forgetting: mean drop from each task's best accuracy to its final accuracy (last task excluded).
Balanced acc and macro F1: all 8 classes together, after the last task.

### improved_noewc_convnext_tiny_384_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 88.7 |  |  |  |
| 1 | 78.5 | 77.2 |  |  |
| 2 | 68.2 | 53.8 | 80.1 |  |
| 3 | 57.7 | 52.1 | 76.3 | 78.1 |

### improved_noewc_convnext_tiny_seed1

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 87.8 |  |  |  |
| 1 | 70.2 | 76.6 |  |  |
| 2 | 62.7 | 44.5 | 81.0 |  |
| 3 | 49.6 | 47.2 | 75.8 | 72.5 |

### improved_noewc_convnext_tiny_seed2

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 85.9 |  |  |  |
| 1 | 68.3 | 79.2 |  |  |
| 2 | 62.4 | 43.9 | 81.2 |  |
| 3 | 48.7 | 46.2 | 77.5 | 73.0 |

### improved_noewc_dinov2_vitb14_full_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 88.0 |  |  |  |
| 1 | 69.2 | 83.6 |  |  |
| 2 | 63.4 | 51.9 | 81.0 |  |
| 3 | 54.5 | 49.0 | 78.6 | 70.8 |

### improved_noewc_dinov2_vitb14_last4_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 84.8 |  |  |  |
| 1 | 70.3 | 76.6 |  |  |
| 2 | 64.3 | 52.2 | 82.1 |  |
| 3 | 54.3 | 50.2 | 78.6 | 69.1 |

### improved_la_convnext_tiny_384_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 88.7 |  |  |  |
| 1 | 74.9 | 75.8 |  |  |
| 2 | 71.5 | 60.2 | 81.1 |  |
| 3 | 61.8 | 59.2 | 76.4 | 73.6 |

### improved_la_convnext_tiny_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 86.5 |  |  |  |
| 1 | 72.2 | 75.4 |  |  |
| 2 | 68.2 | 60.4 | 77.4 |  |
| 3 | 57.1 | 57.8 | 75.4 | 72.5 |

### frozen_ncm_densenet201_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 63.9 |  |  |  |
| 1 | 34.9 | 47.4 |  |  |
| 2 | 33.6 | 29.4 | 57.3 |  |
| 3 | 22.1 | 23.4 | 54.9 | 46.6 |

### frozen_head_densenet201_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 79.5 |  |  |  |
| 1 | 62.5 | 65.4 |  |  |
| 2 | 60.9 | 42.6 | 69.1 |  |
| 3 | 48.0 | 42.4 | 63.1 | 49.4 |

### frozen_joint_densenet201_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| all (joint) | 53.8 | 43.6 | 65.7 | 46.6 |
