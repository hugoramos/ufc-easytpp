# BRACIS 2026: talk script (12 min + 3 min Q&A)

Goal: 12:00 total. The 12 content slides take about 55 s each (around 120 words at a calm pace). Title and thank-you slides are short.
Study the text, do not read it. If you forget the words, say the **key sentence** of the slide and move on.

| # | Slide | Time | Cumulative |
|---|-------|------|------------|
| 1 | Title | 0:15 | 0:15 |
| 2 | Motivation: train short, test long | 0:55 | 1:10 |
| 3 | Background: the Hawkes process | 1:00 | 2:10 |
| 4 | From THP to RoTHP | 0:55 | 3:05 |
| 5 | The problem: RoTHP oscillates | 0:55 | 4:00 |
| 6 | Trigonometric to hyperbolic | 0:55 | 4:55 |
| 7 | Decay with theta' | 1:00 | 5:55 |
| 8 | Why the decay is guaranteed (figure) | 1:00 | 6:55 |
| 9 | Experimental setup | 0:55 | 7:50 |
| 10 | Results table (L = 50) | 1:05 | 8:55 |
| 11 | NLL vs. test length | 0:45 | 9:40 |
| 12 | Heatmap, all settings | 0:55 | 10:35 |
| 13 | Conclusion | 1:00 | 11:35 |
| 14 | Thank you | 0:10 | 11:45 |

About 15 s of margin for pauses and slide changes.

---

## 1. Title (0:15)
Good morning. I am Hugo Ramos Soares, from the Federal University of Ceará. This is joint work with César Lincoln Mattos and João Paulo Gomes. I will present HoTHP, a Transformer Hawkes Process for length extrapolation.

## 2. Motivation: train short, test long (0:55)
**Key sentence:** we want to train on short sequences and still be reliable on much longer ones.

Event sequences are everywhere: messages in social networks, visits in healthcare records, alerts in telemetry, failures in building maintenance. And these sequences are getting longer every year. The problem is that Transformers are quadratic in the sequence length, so training on very long sequences is expensive. In language models, this problem has a name: "train short, test long". We train on short sequences, as on the left of the figure, and then use the model on much longer ones, on the right. Following ALiBi, we say a model extrapolates when its performance stays stable as the test length grows compared to the training length. Here, performance means log-likelihood. In temporal point processes, there is still no consolidated model that does this well.

## 3. Background: the Hawkes process (1:00)
**Key sentence:** in a Hawkes process, the influence of a past event decays exponentially.

A temporal point process describes events in continuous time. We describe it with the conditional intensity, lambda, which is the instantaneous rate of events given the history. In a Hawkes process, every past event excites future events. The intensity is a base rate, mu, plus a sum of contributions from past events. The most common kernel is exponential: alpha times e to the minus beta delta t. You can see it in the figure: every event creates a jump in the intensity, and then the jump decays back to the base rate. This is the key idea of this talk: the influence of a past event decays exponentially with time. To train these models, we maximize the log-likelihood, and in the results I will report the negative log-likelihood, so lower is better.

## 4. From THP to RoTHP (0:55)
**Key sentence:** RoTHP is time invariant, but cosine and sine oscillate.

The Transformer Hawkes Process, THP, brought self-attention to point processes. It adds a sinusoidal encoding of the absolute time of each event to the embedding. The problem is that it depends on absolute time: if we shift all timestamps by a constant, the predictions change. RoTHP fixes this. It adapts rotary position embeddings, RoPE, to continuous time. The query and the key are rotated by 2 by 2 rotation matrices, and when we take the dot product, the two rotations combine into a single rotation by the time difference. So the attention score depends only on delta t, and the model is time invariant. That is the good part. The bad part is that cosine and sine oscillate, so the score has no recency bias.

## 5. The problem: RoTHP attention oscillates (0:55)
**Key sentence:** a distant event can get more attention than a recent one.

Here we compare the attention profile of each model with the true Hawkes kernel, the dashed line. The Hawkes kernel goes down monotonically: older events always matter less. The blue line, RoTHP, goes up and down. This means that a distant event can receive a higher score than a recent event, just because of the phase of the oscillation. This gets worse when we extrapolate. On longer sequences, the time differences reach values that the model never saw during training, and in that region the phase is basically arbitrary. So what we want is two properties together: the time invariance of RoTHP, and an exponential decay bias, aligned with the Hawkes process itself. The red line, HoTHP, is what we propose.

## 6. From trigonometric to hyperbolic rotation (0:55)
**Key sentence:** cosh and sinh do not oscillate, but they grow.

Our idea comes from HoPE, a recent work in language modeling. We keep the same block structure, but we replace the trigonometric rotation with a hyperbolic one: cosine becomes hyperbolic cosine, and sine becomes hyperbolic sine. The figure shows the difference for a single frequency. The blue curve, cosine, oscillates. The hyperbolic functions are monotonic, so the oscillation disappears. But there is a problem: cosh and sinh grow with the time difference. If we used them directly, the score would grow with distance, and distant events would dominate, which is the opposite of what we want. So we need a way to control this growth, and this is the next slide.

## 7. Guaranteed decay with a learnable theta' (1:00)
**Key sentence:** theta' is always larger than every theta, by construction.

Following HoPE, we multiply the score by a damping factor, e to the minus delta t times theta prime, where theta prime is a learnable parameter. If we expand the score for one pair of dimensions, we get a cosh part and a sinh part, both multiplied by the damping factor. The important condition is this: theta prime must be larger than the largest frequency theta. Then the damping wins over the hyperbolic growth, and the score goes to zero exponentially as the time difference grows. Since theta prime is learned, we cannot just fix it, so we build the constraint into the parameterization: theta prime is a softplus, plus the maximum theta, plus a small epsilon. The optimizer can move it freely, but it can never break the constraint. And because the decay is part of the kernel, it holds for any time difference.

## 8. Why the decay is guaranteed (1:00)
**Key sentence:** on a log scale, the slopes add, and the result goes down only if theta' > theta.

Let me show this visually. On the left, cosh and sinh in blue grow without bound, while the damping factor in green goes to zero. Who wins? The middle panel answers this. It is on a log scale, where exponentials become straight lines, and multiplying two exponentials means adding their slopes. Cosh goes up with slope theta. The damping goes down with slope minus theta prime. So the product, in red, has slope theta minus theta prime. This slope is negative only if theta prime is larger than theta. The dotted line shows what happens when the constraint is violated: the score grows. On the right, with our constraint, both terms go to zero exponentially. The rest of the model follows THP, and time enters only through this kernel.

## 9. Experimental setup (0:55)
**Key sentence:** same framework, same data, only the attention kernel changes.

To test this, we use synthetic data generated by multivariate Hawkes processes with two event types, so we know the true process. We use two regimes. In slow decay, beta is 0.02, so distant events still matter. In fast decay, beta is 0.5, so only recent events matter. For each case, we have 500 training, 150 validation and 200 test sequences. We train on short sequences, from 10 to 100 events, and test on sequences 2, 5 and 10 times longer, which means up to 1,000 events. The comparison is controlled: HoTHP and RoTHP are both implemented in EasyTPP, and the only difference is the attention kernel. We use 5 seeds and a one-sided Wilcoxon signed-rank test.

## 10. Results table, L = 50 (1:05)
**Key sentence:** in fast decay, HoTHP stays flat while RoTHP degrades.

This table is for training length 50. Look first at the fast decay rows. RoTHP starts at 1.68 and goes up to 2.25 at 10 times the training length. HoTHP stays at 1.69 in every column: it is basically flat. At 10 times, the gap is 0.55 nats, and it is statistically significant. Now look at the standard deviations. At 10 times, RoTHP has 0.25, and HoTHP has 0.01. So HoTHP is not only better on average, it is also much more stable across seeds. In slow decay, HoTHP is also better at every extrapolation scale, but the margins are smaller and not significant for this training length. One honest note: in the first column, with no extrapolation, RoTHP is slightly better, by about 0.01. The advantage appears exactly when we extrapolate.

## 11. NLL as the test length grows (0:45)
**Key sentence:** the blue line goes up, the red line stays flat.

This is the same result as a picture. On the horizontal axis, the extrapolation factor. On the vertical axis, the negative log-likelihood. In fast decay, on the left, the blue line, RoTHP, goes up quickly as the test sequences get longer, and the error bars get wider. The red line, HoTHP, stays flat, close to its in-distribution value. In slow decay, on the right, we see the same pattern, but the gap is smaller.

## 12. HoTHP advantage across all settings (0:55)
**Key sentence:** the shorter the training and the longer the test, the bigger the gain.

Now all combinations together. Each cell is the NLL of RoTHP minus the NLL of HoTHP, so green means HoTHP is better. The rows are training lengths and the columns are extrapolation factors. In fast decay, on the left, every cell is green and significant: 12 out of 12. And look at the pattern: the darkest cell is at the top right, with the shortest training, 10 events, and the longest extrapolation, 10 times. There the gain is more than 1.5 nats. So the less data we see in training, the more the decay bias helps. In slow decay, on the right, the gains are smaller, but 9 out of 12 are still significant. So the benefit is not limited to fast processes.

## 13. Conclusion (1:00)
**Key sentence:** the attention decays exponentially, like the Hawkes kernel itself.

To conclude. We proposed HoTHP, which replaces the trigonometric kernel of RoTHP with a hyperbolic kernel and a learnable decay, theta prime, always larger than every frequency. As a result, the attention score decays exponentially, with the same form as the Hawkes kernel. This is not an accident: it is the inductive bias that motivates the model. HoTHP also keeps the time invariance of RoTHP. In the train short, test long setting, it gives a stable log-likelihood, lower variance across seeds, and better alignment with the true kernel. The main limitation is that we only evaluated synthetic data. This gave us control over the generating process, but real data can be more complex. So the next step is real-world data, such as financial transactions, social networks and seismic data.

## 14. Thank you (0:10)
Thank you very much for your attention. I am happy to take your questions.

---

## Likely questions (short answers)
- **Why only synthetic data?** To control the generating process and isolate the effect of the positional kernel. Real data is future work.
- **Why is RoTHP better at 1x?** There is no extrapolation there, so both fit the training regime, and the gap is small (0.008 nats in slow decay, 0.015 nats in fast decay).
- **What about ALiBi?** ALiBi decays linearly, which does not match the exponential Hawkes kernel (backup slide with the attention profiles).
- **Why is slow decay not significant for L = 50?** With slow decay, the time differences that matter are smaller, so the oscillation of RoTHP hurts less. p = 0.062 at 10x.
- **Does it overflow?** No. cosh and sinh are combined with the damping factor, and since theta' > max theta, all exponents are negative.
- **Does the attention weight of distant events go to zero?** Not exactly. What goes to zero is the score, before the softmax. So distant events end up with a neutral score, close to zero, that no longer depends on their content. Only recent events can stand out, up or down. That is the recency bias.
- **Is the decay monotonic?** Not necessarily. The guarantee is an exponential bound: the absolute value of the score is below C times e to the minus (theta' minus max theta) delta t.
- **Is the sinh term monotonic?** No: it starts at zero and rises briefly before decaying. What is guaranteed is that every term goes to zero exponentially.
- **Do the sequences have exactly L events?** At most L. The simulator stops at L events or at a time horizon. In slow decay, the short sequences end up a bit below the target (for example, about 7 events for L = 10), because the process starts with a low intensity.
- **Architecture details?** Backup slide with the full architecture (normalization, no time in the embeddings, intensity head).
- **Per training length?** Backup slides with the NLL per training length.
