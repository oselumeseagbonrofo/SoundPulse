# CED-Tiny Prototypical Network Experiment

## Protocol

- Manifest: `ml\data\curated\soundpulse_evaluation_manifest.v1.json`
- Shared caps: train=128, validation=64, test=64
- Split counts: train=945, validation=321, test=510
- Joint training: 70 episodes (5-shot support, 5 query per class)
- Model selection: Best validation Macro F1 (test split held out strictly until final evaluation)

## Aggregate Test Comparison (n=510)

| Model | Accuracy | Macro F1 | Macro Recall | Macro Precision | Fisher Ratio | Silhouette (Eucl.) | Mean Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen CED-Tiny (L2 Baseline) | 0.8157 | 0.8107 | 0.8331 | 0.8098 | 1.4262 | 0.1265 | 0.1592 |
| Frozen CED-Tiny (Raw Euclidean) | 0.8196 | 0.8142 | 0.8330 | 0.8187 | 1.2829 | 0.1231 | 36.2085 |
| Head-Only ProtoNet | 0.8294 | 0.8382 | 0.8460 | 0.8395 | 3.8777 | 0.2215 | 6.7008 |
| Joint ProtoNet (Backbone + Head) | 0.8353 | 0.8373 | 0.8494 | 0.8369 | 3.5687 | 0.2218 | 5.2418 |

## Few-Shot K-Shot Test Evaluation (50 random support trials per K)

| Model | 1-Shot Acc | 1-Shot F1 | 3-Shot Acc | 3-Shot F1 | 5-Shot Acc | 5-Shot F1 | 10-Shot Acc | 10-Shot F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen CED-Tiny (L2 Baseline) | 0.6225 | 0.6002 | 0.7440 | 0.7332 | 0.7762 | 0.7718 | 0.7926 | 0.7889 |
| Frozen CED-Tiny (Raw Euclidean) | 0.5736 | 0.5608 | 0.7290 | 0.7271 | 0.7649 | 0.7665 | 0.7891 | 0.7917 |
| Head-Only ProtoNet | 0.7517 | 0.7592 | 0.8098 | 0.8151 | 0.8145 | 0.8214 | 0.8247 | 0.8306 |
| Joint ProtoNet (Backbone + Head) | 0.7569 | 0.7571 | 0.8120 | 0.8112 | 0.8229 | 0.8227 | 0.8301 | 0.8293 |

## Per-Class Test Recall

| Class | Frozen CED-Tiny (L2 Baseline) | Frozen CED-Tiny (Raw Euclidean) | Head-Only ProtoNet | Joint ProtoNet (Backbone + Head) | Delta (Joint - L2 Baseline) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fire_alarm | 0.8000 | 0.7636 | 0.8727 | 0.8182 | +0.0182 |
| clock_alarm | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +0.0000 |
| door_knock | 0.8750 | 0.8594 | 0.8281 | 0.8594 | -0.0156 |
| doorbell | 0.7647 | 0.7647 | 0.8235 | 0.7941 | +0.0294 |
| crying_baby | 0.8718 | 0.7949 | 0.8462 | 0.8462 | -0.0256 |
| water_running | 0.9062 | 0.9062 | 0.9688 | 0.9219 | +0.0157 |
| dog_barking | 0.7500 | 0.7500 | 0.7344 | 0.7656 | +0.0156 |
| door_wood_creaking | 0.7656 | 0.8281 | 0.8281 | 0.8438 | +0.0782 |
| speech | 0.6719 | 0.7188 | 0.6875 | 0.7188 | +0.0469 |
| background | 0.9259 | 0.9444 | 0.8704 | 0.9259 | +0.0000 |
