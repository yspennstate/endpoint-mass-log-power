# Endpoint mass of equilibrium measures for a logarithmic plus a power interaction

Yitzchak Shmalo. Paper: [main.pdf](main.pdf).

For the probability measure on [0,1] minimizing the energy of log(1/r) + t r^(-s), with 0 < s < 1 and
0 <= t <= 1, the mass of an interval of length h at either end is comparable to sqrt(h / (1 + t h^(-s))),
with constants depending only on s. The density has a power series about 1/2 with only even powers and
nonnegative coefficients. Near the endpoints the density is comparable to (h + t h^(1-s))^(-1/2), where h is
the distance to the endpoint.

`code/endpoint_mass.py` computes the figure and the numbers of the last section; its output is
`code/output.txt`. It needs numpy and matplotlib: `python code/endpoint_mass.py`.

Build the paper with `tectonic main.tex`.
