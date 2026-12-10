# Fixed-point argument

This proof applies to the v0.6-style internal update used in the bounded scratch hierarchy. An observed input sequence and the model weights are held fixed. Fine feedback positions have their fine-chunk end time as rank; coarse feedback positions have the end time of their last fine chunk. At equal rank the two coordinates can be grouped together.

The original two feedback inputs are shifted right in their respective streams. Bottom-up causal attention never looks to a later position. The top-down path uses earlier parent states and earlier local teacher states during the fixed-input probe. For the feedback proposal at rank (r), the resulting dependencies on old feedback are restricted to ranks less than (r). The coarse proposal aggregates fine mismatches only within its own completed group; at the last fine position, shifting still excludes feedback of the same rank.

For a fixed input, write this proposal as `u_r(z_<r)`. Change the additive accumulator to:

```text
z_next[r] = rho * z[r] + (1 - rho) * u_r(z_<r),  0 <= rho < 1
```

A fixed point must satisfy `z*[r] = u_r(z*_<r)`, so it exists and is unique by ascending rank. The first rank is a scalar-coefficient averaging recursion with a constant target. If earlier ranks converge, continuity of the finite-weight proposal makes the next rank's target converge. Its averaging recursion then converges to that target. Induction proves convergence on the finite rank set.

In the prototype, three seeds, three input lengths and three initial states were checked against a separate ascending-rank solver. At 32 rounds the largest absolute error in the random-weights probe was about 4.4e-7. This is neither an all-input finite-precision guarantee nor a uniform contraction rate. It does not cover RecGen advancing the observed prefix or arbitrary feedback connections at the same rank. Altering the causal order requires revisiting the argument.
