| Run | Replay | KD | EWC | Avg accuracy (%) | Avg forgetting (points) | Balanced acc (%) | Macro F1 (%) | Minutes |
|---|---|---|---|---|---|---|---|---|
| finetune_seed0 |  |  |  | 23.7 | 84.0 | 23.3 | 1.7 | 28.0 |
| ewc_seed0 |  |  | yes | 24.3 | 86.4 | 24.1 | 1.8 | 39.4 |
| replay_seed0 | yes |  |  | 44.1 | 41.8 | 44.9 | 35.8 | 36.0 |
| replay_kd_seed0 | yes | yes |  | 52.3 | 28.7 | 48.8 | 44.9 | 44.3 |
| replay_kd_ewc_seed0 | yes | yes | yes | 50.1 | 30.6 | 48.0 | 42.9 | 58.0 |
| improved_seed0 | yes | yes | yes | 58.0 | 19.3 | 52.7 | 47.1 | 58.5 |
| joint_seed0 |  |  |  | 54.0 | - | 48.1 | 51.2 | 25.5 |

Avg accuracy: mean test accuracy over the 4 tasks after the last task.
Avg forgetting: mean drop from each task's best accuracy to its final accuracy (last task excluded).
Balanced acc and macro F1: all 8 classes together, after the last task.

### finetune_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 79.2 |  |  |  |
| 1 | 0.0 | 91.3 |  |  |
| 2 | 0.0 | 0.0 | 81.5 |  |
| 3 | 0.0 | 0.0 | 0.0 | 94.9 |

### ewc_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 83.4 |  |  |  |
| 1 | 0.0 | 93.1 |  |  |
| 2 | 0.0 | 0.0 | 82.8 |  |
| 3 | 0.0 | 0.0 | 0.0 | 97.2 |

### replay_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 84.4 |  |  |  |
| 1 | 54.6 | 75.8 |  |  |
| 2 | 26.8 | 0.0 | 81.4 |  |
| 3 | 24.2 | 29.8 | 62.3 | 60.1 |

### replay_kd_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 82.9 |  |  |  |
| 1 | 66.6 | 72.0 |  |  |
| 2 | 48.5 | 21.3 | 82.3 |  |
| 3 | 43.6 | 29.9 | 77.4 | 58.4 |

### replay_kd_ewc_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 83.5 |  |  |  |
| 1 | 68.3 | 70.8 |  |  |
| 2 | 47.3 | 13.1 | 81.7 |  |
| 3 | 42.4 | 26.6 | 75.1 | 56.2 |

### improved_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 84.3 |  |  |  |
| 1 | 69.5 | 71.3 |  |  |
| 2 | 66.0 | 49.7 | 74.7 |  |
| 3 | 55.6 | 45.2 | 71.7 | 59.6 |

### joint_seed0

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| all (joint) | 65.7 | 43.3 | 79.7 | 27.5 |
