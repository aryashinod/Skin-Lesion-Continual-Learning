| Run | Backbone | Frozen | Replay | KD | EWC | Avg accuracy (%) | Avg forgetting (points) | Balanced acc (%) | Macro F1 (%) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| improved_noewc_convnext_tiny_seed0 | convnext_tiny |  | yes | yes |  | 64.0 | 24.1 | 58.8 | 50.9 | 28.3 |
| improved_noewc_seed0 | densenet201 |  | yes | yes |  | 62.0 | 20.2 | 57.4 | 51.0 | 44.4 |
| joint_fixed_convnext_tiny_seed0 | convnext_tiny |  |  |  |  | 61.9 | - | 54.8 | 55.9 | 16.2 |
| joint_fixed_seed0 | densenet201 |  |  |  |  | 62.3 | - | 57.3 | 58.7 | 25.4 |
| frozen_ncm_convnext_tiny_seed0 | convnext_tiny | yes |  |  |  | 31.2 | 24.5 | 36.9 | 24.8 | 0.0 |
| frozen_ncm_dinov2_vitb14_seed0 | dinov2_vitb14 | yes |  |  |  | 35.8 | 26.4 | 38.7 | 27.7 | 0.0 |
| frozen_head_convnext_tiny_seed0 | convnext_tiny | yes | yes |  |  | 51.2 | 24.5 | 50.8 | 37.8 | 0.3 |
| frozen_head_dinov2_vitb14_seed0 | dinov2_vitb14 | yes | yes |  |  | 54.5 | 26.0 | 53.8 | 40.6 | 0.3 |
| frozen_joint_convnext_tiny_seed0 | convnext_tiny | yes |  |  |  | 52.2 | - | 51.2 | 42.7 | 0.1 |
| frozen_joint_dinov2_vitb14_seed0 | dinov2_vitb14 | yes |  |  |  | 54.5 | - | 54.8 | 45.9 | 0.1 |

Avg accuracy: mean test accuracy over the 4 tasks after the last task.
Avg forgetting: mean drop from each task's best accuracy to its final accuracy (last task excluded).
Balanced acc and macro F1: all 8 classes together, after the last task.

### improved_noewc_convnext_tiny_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 86.2 |  |  |  |
| 1 | 68.9 | 79.1 |  |  |
| 2 | 63.9 | 49.0 | 81.4 |  |
| 3 | 49.3 | 49.5 | 75.6 | 81.5 |

### improved_noewc_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 84.0 |  |  |  |
| 1 | 72.2 | 71.8 |  |  |
| 2 | 64.8 | 42.9 | 79.4 |  |
| 3 | 53.8 | 45.3 | 75.4 | 73.6 |

### joint_fixed_convnext_tiny_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| all (joint) | 67.3 | 64.4 | 79.8 | 36.0 |

### joint_fixed_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| all (joint) | 66.3 | 58.7 | 78.9 | 45.5 |

### frozen_ncm_convnext_tiny_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 60.1 |  |  |  |
| 1 | 27.3 | 48.8 |  |  |
| 2 | 24.7 | 29.8 | 56.9 |  |
| 3 | 17.3 | 23.9 | 51.0 | 32.6 |

### frozen_ncm_dinov2_vitb14_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 66.2 |  |  |  |
| 1 | 37.8 | 53.8 |  |  |
| 2 | 36.0 | 27.2 | 60.3 |  |
| 3 | 24.6 | 18.5 | 57.9 | 42.1 |

### frozen_head_convnext_tiny_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 73.9 |  |  |  |
| 1 | 56.9 | 66.3 |  |  |
| 2 | 56.4 | 36.3 | 70.5 |  |
| 3 | 37.3 | 38.4 | 61.5 | 67.4 |

### frozen_head_dinov2_vitb14_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 79.5 |  |  |  |
| 1 | 64.6 | 67.5 |  |  |
| 2 | 62.9 | 38.1 | 74.4 |  |
| 3 | 40.4 | 36.3 | 66.6 | 74.7 |

### frozen_joint_convnext_tiny_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| all (joint) | 49.6 | 42.7 | 65.8 | 50.6 |

### frozen_joint_dinov2_vitb14_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| all (joint) | 55.1 | 42.0 | 70.3 | 50.6 |
