# BRACIS 2026: talk script (12 min + 3 min Q&A)

Target: 12:00 total. Cumulative time in brackets. Slides 15+ are backup (only for questions).

| # | Slide | Time | Cumulative |
|---|-------|------|------------|
| 1 | Title | 0:20 | 0:20 |
| 2 | Motivation: train short, test long | 1:00 | 1:20 |
| 3 | Background: the Hawkes process | 1:10 | 2:30 |
| 4 | From THP to RoTHP | 1:00 | 3:30 |
| 5 | The problem: RoTHP oscillates | 1:00 | 4:30 |
| 6 | Trigonometric to hyperbolic | 1:00 | 5:30 |
| 7 | Decay with theta' | 1:10 | 6:40 |
| 8 | Why the decay is guaranteed (figure) | 0:50 | 7:30 |
| 9 | Experimental setup | 0:50 | 8:20 |
| 10 | Results table (L = 50) | 1:10 | 9:30 |
| 11 | NLL vs. test length | 0:40 | 10:10 |
| 12 | Heatmap, all settings | 0:50 | 11:00 |
| 13 | Conclusion | 0:50 | 11:50 |
| 14 | Thank you | 0:10 | 12:00 |

## 1. Title
Good morning. I am Hugo Ramos Soares, from the Federal University of Ceará. This is joint work with César Lincoln Mattos and João Paulo Gomes. I will present HoTHP, a Transformer Hawkes Process built for length extrapolation.

## 2. Motivation
Event sequences are everywhere, and they are getting longer. Transformers are quadratic in the sequence length, so training on very long sequences is expensive. In language models, a common answer is "train short, test long": train on short sequences, then use the model on much longer ones. We say a model extrapolates when its performance stays stable as the ratio between test length and train length grows. In TPPs, there is still no consolidated model that does this well.

## 3. Hawkes process
A temporal point process is described by its conditional intensity. In a Hawkes process, each past event excites future events, and its influence decays exponentially with the elapsed time. Keep this in mind: exponential decay is the key idea of this talk. We train with the log-likelihood and report the negative log-likelihood.

## 4. THP to RoTHP
THP adds a sinusoidal encoding of the absolute time, so shifting all timestamps changes the predictions. RoTHP fixes this with rotary embeddings: rotating q and k makes the score depend only on the time difference. So RoTHP is time invariant. The problem is that cosine and sine oscillate.

## 5. The problem
Here is the attention profile compared with the true Hawkes kernel. The RoTHP score goes up and down, so a distant event can receive more attention than a recent one. When we test on longer sequences, the time differences reach values never seen in training, and the phase there is arbitrary. We want two things together: time invariance and an exponential decay bias.

## 6. Hyperbolic rotation
Following HoPE, from language modeling, we replace the trigonometric block with a hyperbolic one. Cosh and sinh are monotonic, so the oscillation disappears. But they grow with the distance, which would give more weight to distant events. We need to control this growth.

## 7. Decay with theta'
We multiply the score by a damping factor with a learnable parameter theta'. If theta' is larger than the largest frequency theta, the damping wins over the hyperbolic growth and the score decays monotonically, like a Hawkes kernel. We guarantee this by construction: theta' is a softplus plus the maximum theta plus a small epsilon. Since the decay is inside the kernel, it holds even for time differences never seen in training.

## 8. Why the decay is guaranteed
Let me show this visually. On the left, cosh and sinh grow without bound, while the damping factor shrinks. In the middle, the same curves on a log scale: exponentials become straight lines, and when we multiply, the slopes add. The product has slope minus theta' minus theta, so it goes down only if theta' is larger than theta. The dotted line shows what happens if the constraint is violated: the score grows. On the right, with our constraint, both terms vanish exponentially, for any time difference, also the ones never seen in training. The rest of the model follows THP; time enters only through this kernel.

## 9. Setup
We use synthetic Hawkes data with two event types, so we know the true process. Two regimes: slow decay, where distant events still matter, and fast decay, where only recent events matter. We train on 10 to 100 events and test up to 10 times longer, up to 1,000 events. HoTHP and RoTHP run on EasyTPP and differ only in the attention kernel. Five seeds, Wilcoxon test.

## 10. Results table
This is for training length 50. In fast decay, HoTHP stays flat around 1.69, while RoTHP goes from 1.68 to 2.25. At 10 times, the gap is 0.55 nats, and it is significant. Look also at the standard deviation: 0.25 for RoTHP and 0.01 for HoTHP, so HoTHP is much more stable across seeds. In slow decay, HoTHP is also better at all scales, but the margins are smaller and not significant for this training length. At 1 times, RoTHP is slightly better: there is no extrapolation there.

## 11. NLL curves
The same story in a picture: the blue line, RoTHP, goes up as the test gets longer; the red line, HoTHP, stays close to its in-distribution value.

## 12. Heatmap
Here are all combinations of training length and extrapolation factor. Green means HoTHP is better. In fast decay, it is significant in all 12 cases, and the gain grows when training is shorter and extrapolation is longer. In slow decay, 9 out of 12 are significant.

## 13. Conclusion
HoTHP replaces the trigonometric kernel with a hyperbolic one plus a learnable decay. The attention then decays exponentially, which matches the Hawkes kernel, and it keeps the time invariance of RoTHP. On synthetic data, it gives stable NLL under extrapolation and lower variance. The main limitation is that we only tested synthetic data; the next step is real-world data such as financial transactions, social networks and seismic data.

## 14. Thank you
Thank you. I am happy to take questions.

## Likely questions (short answers)
- **Why only synthetic data?** To control the generating process and isolate the effect of the positional kernel. Real data is future work.
- **Why is RoTHP better at 1x?** No extrapolation there; both fit the training regime, and the gap is small (0.008 nats slow, 0.015 nats fast).
- **What about ALiBi?** ALiBi decays linearly, which does not match the exponential Hawkes kernel (backup slide with the attention profiles).
- **Why not significant in slow decay for L = 50?** With slow decay the time differences are smaller, so the oscillation of RoTHP hurts less. p = 0.062 at 10x.
- **Does it overflow?** cosh and sinh are combined with the damping factor; since theta' > max theta, all exponents are negative.
- **Architecture details?** Backup slide with the full architecture (normalization, no time in the embeddings, intensity head).
- **Is the sinh term monotonic?** No: it starts at zero and rises briefly before decaying. What is guaranteed is that every term goes to zero exponentially.
- **Per training length?** Backup slides with the NLL per training length.
