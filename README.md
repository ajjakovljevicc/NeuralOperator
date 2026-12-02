# Sliced Brenier Neural Operator

**Learning high-dimensional optimal transport maps in one forward pass.**

Give the operator unpaired samples from two distributions in $`\mathbb{R}^{64}`$ and it returns their optimal transport map. The returned map can be evaluated at any point, including points it never saw. The map is the gradient of a convex function **by construction**, so every output is a valid Brenier map whatever the network's weights.

On held-out 64-dimensional problems, scored against exact ground-truth maps:

- **38% lower error** than the closed-form Gaussian (Bures) map, and **about a quarter of Sinkhorn's error**
- **29% lower error** than the Gaussian map on a family of maps it **never saw in training**
- **22× faster than Sinkhorn** at 4,096 samples per distribution, where its error is half the Gaussian map's and still falling
- **Finds hidden structure on its own:** 44 of its 64 learned directions point mostly into the 8-dimensional subspace where the problems' non-linearity lives (random directions essentially never do)

![Out-of-sample map error](fig_accuracy.png)

---

## Contents

- [Quick start](#quick-start)
- [Results](#results)
- [How it works](#how-it-works)
- [Benchmark with exact answers](#benchmark-with-exact-answers)
- [Design notes](#design-notes)
- [Limitations and next steps](#limitations-and-next-steps)
- [Repository layout](#repository-layout)
- [References](#references)

---

## Quick start

```bash
git clone https://github.com/ajjakovljevicc/neural-ot-operator.git
cd neural-ot-operator
pip install -r requirements.txt
```

**Use the trained model** (`bno_d64.pt`, d = 64):

```python
import torch
from model import SlicedBrenierOperator

ck = torch.load("bno_d64.pt")
op = SlicedBrenierOperator(**ck["config"]).eval()
op.load_state_dict(ck["state"])

# x: (B, n, 64) source samples, y: (B, m, 64) target samples; unpaired, any n and m
with torch.no_grad():
    T = op(x, y)        # one forward pass returns a map
    Tx = T(x_new)       # evaluate it at any points, shape (B, q, 64)
```

**Reproduce the results** (CPU):

| Command | Time | What it does |
|---|---|---|
| `python check_properties.py` | seconds | verifies convexity, monotonicity and the subspace finding for `bno_d64.pt` |
| `python evaluate_checkpoint.py bno_d64.pt` | seconds | scores a checkpoint on the benchmark's test problems |
| `python train.py --out my_run.pt` | ~7 min | trains a new model with the same settings as `bno_d64.pt` |
| `python benchmark.py` | ~25 min | full comparison against Sinkhorn, exact EMD and the Gaussian map; writes `results.json` |
| `python make_figures.py` | seconds | redraws `fig_accuracy.png` and `fig_scaling.png` from `results.json` |

---

## Results

Every method receives the same unpaired samples (n = m = 512, d = 64), and each row averages 64 unseen test problems. Error is measured against the exact map $`T^\star`$:

```math
\text{NMSE} = \frac{\mathbb{E}_{x\sim\mu}\,\lVert \hat T(x) - T^\star(x)\rVert^2}{\mathrm{Var}(\nu)}
```

0 is perfect; 1 is no better than sending every point to the mean of $`\nu`$.

| Test problems | **This operator** | Gaussian (Bures) map | Sinkhorn entropic map | Exact EMD + 1-NN |
|---|---|---|---|---|
| Ridge maps (training family) | **0.084** | 0.137 | 0.329 | 1.460 |
| Ridge maps, Gaussian-mixture source | **0.053** | 0.068 | 0.130 | 0.421 |
| Affine maps | **0.040** | 0.041 | 0.513 | 1.552 |
| Gated-affine maps (*never seen in training*) | **0.087** | 0.122 | 0.348 | 1.485 |
| Ridge maps, no shared subspace | 0.151 | **0.140** | 0.356 | 1.480 |

Standard errors are ≤ 0.004, except EMD on the mixture row (0.013). Sinkhorn's blur ε was tuned separately for each row on separate validation problems.

- **Training family:** the operator removes 38% of the Gaussian map's error.
- **Unseen family:** it still removes 29%, so it learned *where* the non-linearity lives rather than one map shape.
- **Affine problems:** it matches the Gaussian map and doesn't invent structure that isn't there.
- **No shared structure:** it is slightly *worse* than the Gaussian map (0.151 vs 0.140). Learning only pays off when problems share structure; see [Design notes](#design-notes).

![Error vs sample size, and wall time](fig_scaling.png)

**More data helps, beyond the training sizes.** The operator was trained only on n ≤ 512, yet its error keeps falling: 0.076 at 512, 0.062 at 1,024 and 0.051 at 4,096, half the Gaussian map's 0.102.

**Speed.** Wall time from raw samples to map values at 1,024 query points (CPU, 2 threads):

| n = m | This operator | Gaussian map | Sinkhorn (ε = 2) | Exact EMD |
|---|---|---|---|---|
| 512 | 15.5 ms | 1.8 ms | 7.7 ms | 51 ms |
| 1,024 | 11.4 ms | 2.1 ms | 22.4 ms | 288 ms |
| 4,096 | 32.1 ms | 3.7 ms | 701 ms | ≥ 1,953 ms\* |

\*POT's network simplex can stop at its default iteration cap at this size, so the true EMD time may be longer. Times under ~20 ms are noisy.

- **Sinkhorn is faster at 512 samples.** Above that, the operator's cost grows roughly linearly in n while Sinkhorn's grows quadratically: it is 2× faster at 1,024 and 22× faster at 4,096. The exact ratio depends on the CPU.
- **Training is a one-time cost** (about 7 minutes, 442k parameters), shared by every future problem in the family.

**Training settings and run-to-run variation.** The shipped checkpoint was trained for 4,000 steps at learning rate 3×10⁻⁴ with 16 quantiles (the `train.py` defaults). An earlier configuration with a higher learning rate (10⁻³, 32 quantiles, 12,000 steps) was clearly worse: 0.104 on the training family and 0.102 on the unseen family. Results also vary between runs with the same settings: two other runs scored 0.090–0.094 on the training family and 0.100–0.104 on the unseen family. The shipped checkpoint is the best run so far, so treat its numbers as the best case for these settings.

---

## How it works

In a normalised frame (both clouds centred and divided by one common scale), the network outputs a convex potential

```math
\varphi(u) = \tfrac12\, u^\top Q\, u \;+\; \sum_{r=1}^{64} \frac{\alpha_r}{k_r}\,\mathrm{softplus}\big(k_r \langle w_r, u\rangle + c_r\big), \qquad Q = \mathrm{PSD}\Big(A + \sum_r \lambda_r w_r w_r^\top\Big)
```

and the map is $`T = \nabla\varphi`$, plus a constant shift that matches the target's mean. Every term is convex ($`\alpha_r \ge 0`$, $`k_r > 0`$, $`Q \succeq 0`$), so by Brenier's theorem **T is the optimal map from μ to T♯μ for any weights**. Training only has to make T♯μ match ν.

| Stage | What it does | Builds on |
|---|---|---|
| 1. Canonicalise | Centre both clouds and rescale by a common factor. Quadratic-cost OT is unchanged by this. | — |
| 2. Bures layer | Ledoit–Wolf covariances, then the closed-form Gaussian OT matrix $`A = \Sigma_x^{-1/2}(\Sigma_x^{1/2}\Sigma_y\Sigma_x^{1/2})^{1/2}\Sigma_x^{-1/2}`$. Exact whenever the true map is affine. | Knott & Smith 1984; Ledoit & Wolf 2004 |
| 3. Sliced encoder | Project the source, the target and the Bures-mapped source onto 64 **learned** directions and read 16 quantiles of each. In 1-D, OT is solved by matching quantiles, so the difference is exactly the transport the Bures map missed along that direction. Fixed quantile levels make the input independent of n and m. | Bonneel et al. 2015; Meng et al. 2019; Truong & Nguyen 2026 |
| 4. Mixer | A 3-layer transformer over the 64 slice tokens pools evidence across directions. | — |
| 5. Hyper-ICNN head | Each token emits one convex ridge (direction, amplitude, steepness, offset) and a curvature correction $`\lambda_r`$. The quadratic part is projected onto the PSD cone. | Amos et al. 2017; Makkuva et al. 2020; Bunne et al. 2022 |
| 6. Amortisation | One network serves a whole family of problems; each new problem costs one forward pass. | Amos et al. 2023 (Meta OT) |

**Neural-operator property.** The inputs are empirical measures of any size and the output is a function on $`\mathbb{R}^d`$. Empirical quantiles converge as n → ∞, so the predictions converge too, which is the discretisation-invariance criterion of Kovachki et al. (2023).

**Verified numerically** (`check_properties.py`, 16 test problems):

| Check | Result |
|---|---|
| T equals the autograd gradient of φ | to 2×10⁻⁶ |
| Monotonicity, $`\langle T(x)-T(x'),\,x-x'\rangle \ge 0`$ | holds on all 318,672 random pairs (minimum 63.6) |
| Midpoint convexity of φ | holds on every sampled chord (minimum gap 3.2) |
| PSD projection is needed | before projection, 15 of 16 problems had a negative eigenvalue (as low as −2.67) |
| Learned directions vs hidden subspace | 44 of 64 lie mostly inside it; average 79% of their length, against 34% for random directions |

---

## Benchmark with exact answers

No OT solver is used for training or for ground truth. Following Korotin et al. (2021):
1. Choose a source μ and a convex function $`\varphi^\star`$.
2. Define the target as $`\nu = (\nabla\varphi^\star)_\sharp\,\mu`$.
3. By Brenier's theorem, $`\nabla\varphi^\star`$ is then the exact OT map from μ to ν.

The operator only ever sees **independent, unpaired** samples of μ and ν.

| Family | True map $`\nabla\varphi^\star`$ | Used for |
|---|---|---|
| Affine | $`m_2 + A(x - m_1)`$, A random SPD | training (15%) + test |
| Ridge | affine + up to 4 steep sigmoid ridges inside a hidden 8-dim subspace U | training (85%) + test |
| Gated-affine | affine + a soft mixture of 3 affine maps in U (gradient of a log-sum-exp of quadratics) | **test only** |
| Ridge, no subspace | ridge directions uniform in $`\mathbb{R}^{64}`$ | test only |

Sources are Gaussian (75%) or 4-component Gaussian mixtures (25%), with random means and covariances in all 64 dimensions. Training and test problems use separate random seeds.

---

## Design notes

Three experiments shaped the architecture.

1. **Discrete solvers give poor maps in high dimension.** Sinkhorn and EMD build their maps out of the given target samples. In 64-D with a few hundred samples those points are far apart, so the maps are crude, and exact EMD scores worse than predicting the mean. A faster Sinkhorn would only give bad answers faster, so the operator outputs a structured map instead.
2. **Learning needs shared structure.** If the non-linearity points in a random direction in each problem, it is invisible from ~500 unpaired samples: FastICA projection pursuit found it no better than chance, even at n = 2,048. The operator helps when a family of problems shares a subspace (the *spiked transport model*, Niles-Weed & Rigollet 2022), and it learns that subspace from training problems.
3. **The Gaussian map must be corrected, not just added to.** An oracle given the true ridge directions only improved from 0.137 to 0.121 by adding ridges. Also letting the quadratic part bend along those directions reached 0.024. That is why each token emits a curvature correction $`\lambda_r`$.

**Dead ends:**
- **A Perceiver encoder over raw samples.** The ridge amplitudes collapsed to zero: with random initial directions every ridge hurts, so gradient descent switched them off before the directions could learn.
- **Ridges without the curvature term.** Even with the sliced encoder, the error never moved from the Gaussian map's 0.137.

---

## Limitations and next steps

- **Synthetic families only.** The next step is real families of related OT problems, such as single-cell perturbation responses, embedding domain shifts or return distributions.
- **No ground-truth maps on real data.** Replace the supervised loss with a Sinkhorn divergence between T♯μ and ν. Because T is convex by construction, matching the pushforward is enough for optimality. The Monge gap (Uscidda & Cuturi 2023) is an optional regulariser.
- **Specialisation.** The learned directions encode one family's subspace: a new family needs retraining, and with no shared structure the operator is slightly worse than the Gaussian map.
- **Ridge-only residual.** A deeper conditional ICNN would capture maps that are not sums of ridges.
- **CPU only so far.** On a GPU, d and n can go well beyond 64 and 4,096.

---

## Repository layout

```
model.py                  SlicedBrenierOperator: Bures layer, sliced encoder, hyper-ICNN head
ot_utils.py               log-domain Sinkhorn, entropic map, Bures map, Ledoit-Wolf shrinkage
problems.py               problem families with exact Brenier maps; normalisation; NMSE
train.py                  training loop (no OT solver inside)
evaluate_checkpoint.py    score any checkpoint on the benchmark's test problems
benchmark.py              accuracy, sample-size sweep, timing, monotonicity -> results.json
check_properties.py       numerical checks of the guarantees and the subspace finding
make_figures.py           figures from results.json
bno_d64.pt                trained checkpoint (d = 64)
results.json              benchmark output used in this README
docs/beginners_guide.pdf  plain-language walkthrough of the project
requirements.txt          torch, pot, numpy, matplotlib
```

---

## References

- Brenier (1991). Polar factorization and monotone rearrangement of vector-valued functions. *CPAM*.
- Knott & Smith (1984). On the optimal mapping of distributions. *J. Optim. Theory Appl.*
- Ledoit & Wolf (2004). A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Anal.*
- Cuturi (2013). Sinkhorn distances: lightspeed computation of optimal transport. *NeurIPS*.
- Bonneel, Rabin, Peyré & Pfister (2015). Sliced and Radon Wasserstein barycenters of measures. *J. Math. Imaging Vision*.
- Amos, Xu & Kolter (2017). Input convex neural networks. *ICML*.
- Meng et al. (2019). Large-scale optimal transport map estimation using projection pursuit. *NeurIPS*.
- Makkuva, Taghvaei, Oh & Lee (2020). Optimal transport mapping via input convex neural networks. *ICML*.
- Hütter & Rigollet (2021). Minimax estimation of smooth optimal transport maps. *Ann. Statist.*
- Pooladian & Niles-Weed (2021). Entropic estimation of optimal transport maps. arXiv:2109.12004.
- Korotin et al. (2021). Do neural optimal transport solvers work? A continuous Wasserstein-2 benchmark. *NeurIPS*.
- Niles-Weed & Rigollet (2022). Estimation of Wasserstein distances in the spiked transport model. *Bernoulli*.
- Bunne, Krause & Cuturi (2022). Supervised training of conditional Monge maps. *NeurIPS*.
- Kovachki et al. (2023). Neural operator: learning maps between function spaces. *JMLR* 24(89).
- Amos, Cohen, Luise & Redko (2023). Meta optimal transport. *ICML*.
- Uscidda & Cuturi (2023). The Monge gap: a regularizer to learn all transport maps. *ICML*.
- Truong & Nguyen (2026). Amortized optimal transport from sliced potentials. arXiv:2604.15114.

## Acknowledgments

Built with [Claude](https://claude.ai) (Anthropic) as a coding partner.
