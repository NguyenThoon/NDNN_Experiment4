# Experiment 4: Shock Generation

This folder is for Experiment 4 from Lorin & Novruzi, "Non-diffusive neural
network method for hyperbolic conservation laws." It uses the inviscid Burgers equation

```text
u_t + (u^2/2)_x = 0
```

on `x in (-1, 2)`. The starting subdomains are `(-1, 1/2)`, `(1/2, 3/2)`,
and `(3/2, 2)`. One shock starts at `x=3/2`. The line starting at `x=1/2`
is mostly a tracking device early on, then becomes useful once the generated
shock appears.

The initial condition is

```text
u(x,0) = 0.75 - tanh(2x),   x < 3/2
u(x,0) = -0.5,              x >= 3/2
```

The smooth left part steepens over time and generates a shock, while the jump at
`x=3/2` gives the problem its initial shock.

The paper text states `T=0.5`, but Figure 8 uses final time `T=3/5` and plots to
about `0.6`. The default here is `--t-final 0.6`.
