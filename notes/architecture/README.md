# Prepared reductions experiment

Can an estimator author express new row mathematics once and get near-native
performance in both R and Python? Start with a private in-memory experiment
on the existing tile interpreter. The current planner, public API, SQL and
ordinary algebra stay in place. This branch starts at bcdb4323.

## Contract

One specification describes a projection, row arithmetic and a choice of
three reductions. The following example gives the negative log likelihood
for a binary response and its first two derivatives.

```text
eta = project(X, b) + offset
p = expit(eta)
q = expit(-eta)
loss = a * (y * softplus(-eta) + (1 - y) * softplus(eta))
u = a * ((1 - y) * p - y * q)
w = a * p * q
output value = sum(loss)
output gradient = transpose(X, u)
output hessian = contract(X, w, X)
```

The compiler reads a closed vocabulary. It never evaluates text as R,
Python or SQL. Bind the design and fixed columns once. Pass coefficients,
offsets, case weights and the names of the desired outputs at invocation.
An unrequested output must not evaluate its arithmetic. A line search
requesting only the value should never allocate the Hessian.

## Evaluation

- Compare against independent dense answers, tiny logistic tails, a second
  objective, signed curvature, dynamic inputs and inactive invalid expressions.
- Measure preparation separately from warm calls. Compare the full step
  with ordinary code and the existing block at equal XtX and BLAS budgets.
  Include small designs and large factor models.
- Evaluate fast and safe alternatives before considering a public interface.
  A successful experiment alone does not justify removing the planner.
