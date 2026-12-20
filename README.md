# When do mixture-of-experts models learn separate roles?

I implemented a small mixture of linear experts in PyTorch to investigate a question that a fitted curve alone cannot answer. **If a function has four straight segments and the model has four experts, will the gate assign a different expert to each segment?**

In the saved V-shaped example, the two dominant experts split near zero. In the W-shaped example, three of the four experts led the gate somewhere along the curve. The same expert led on two separate intervals, and the fit missed parts of both descending slopes.

## Hypothesis and test

I expected each linear expert to specialize in one segment. This predicts a change in the highest gate weight near each corner and a different leading expert on each segment. I checked both the routing pattern and how closely the prediction followed the data.

| Experiment | Target before noise | Samples | Noise SD | Experts | Adam learning rate | Epochs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [V shape](train_v_shape.py) | `abs(x)` on [−5, 5] | 1,000 | 0.10 | 2 | 0.05 | 500 |
| [W shape](train_w_shape.py) | `abs(abs(x) − 2)` on [−4, 4] | 2,000 | 0.05 | 4 | 0.02 | 800 |

**Reading the plots.** Gray dots show noisy training data. The colored curve shows the prediction averaged across experts using the gate weights. Each point takes the color of the expert with the largest weight. An expert can contribute even when its color never appears.

## Results

### V shape — two experts split near the corner

![The red expert leads to the left of zero and the blue expert leads to the right. The prediction follows both slopes.](assets/v_shape_result.png)

Expert A leads on the descending side, and B leads on the ascending side. The transition near zero and the close fit on both sides support the hypothesis for this run.

### W shape — four segments, three visible leaders

![The leading expert changes from red to green, back to red, then orange. The fitted curve misses parts of the descending slopes.](assets/w_shape_result.png)

The target changes direction at −2, 0 and 2. The visible sequence is **A → C → A → D**. A leads on two separated regions, while B never visibly leads. Around x = −3 and x = 1, the fitted curve is noticeably flatter than the target.

This run does not support one expert per segment. The plot alone cannot establish that B was unused or that three experts were sufficient. The fit also leaves open whether overlapping gate weights or the individual expert slopes explain the errors.

## How the model works

[The model](src/model.py) pairs linear regressors with a gating network using 20 hidden units, ReLU and softmax. The gate assigns a weight to each expert for each input. The training objective combines these weights with how closely each expert predicts the target.

```python
squared_error = (target_expanded - expert_outputs).pow(2).sum(dim=2)
likelihood = torch.exp(-0.5 * squared_error)
weighted_likelihood = (gate_probs * likelihood).sum(dim=1)
loss = -torch.log(weighted_likelihood + 1e-8).mean()
```

## Run the experiments

```bash
git clone https://github.com/Kongdataif/MoE-toy-implementation.git
cd MoE-toy-implementation
python -m pip install torch matplotlib numpy
python train_v_shape.py
python train_w_shape.py
```

Each script opens a plot. Close the W plot to see the leading expert and its gate weight at x = −3, −1, 1 and 3. The scripts do not fix a random seed, so the assignments can vary.

## Limits and next experiment

These figures show individual training runs. Sample count, noise, learning rate and training duration also differ, so the comparison cannot isolate the effect of shape complexity.

To test whether the W pattern persists, I would hold the W data and training settings fixed, vary initialization across seeds, and compare three and four experts. I would report each expert’s mean gate weight and share of top assignments alongside per-segment error on a held-out grid. This would distinguish a rarely dominant expert from one that contributes very little.

## Reference

Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). *Adaptive Mixtures of Local Experts*. Neural Computation, 3(1), 79–87.

[Project overview](https://hyejin-lee-portfolio.datandinfor.workers.dev/en/projects/moe/) | [Portfolio](https://hyejin-lee-portfolio.datandinfor.workers.dev/en/)
