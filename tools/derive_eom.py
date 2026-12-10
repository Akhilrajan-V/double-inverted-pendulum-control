"""Symbolic check of the equations of motion in docs/equations_of_motion.md.

Derives Euler-Lagrange equations for the double inverted pendulum on a cart
with SymPy, confirms they equal the manipulator form M qdd + C qd + G = B F,
checks that Mdot - 2C is skew-symmetric, and prints the upright linearization
for the nominal parameters.

Usage:  python tools/derive_eom.py      (needs sympy and numpy)
"""

import numpy as np
import sympy as sp

t = sp.symbols("t")
M0, m1, m2, l1, l2, g, F = sp.symbols("M0 m1 m2 l1 l2 g F", positive=True)
x, th1, th2 = (sp.Function(n)(t) for n in ("x", "th1", "th2"))
q = sp.Matrix([x, th1, th2])
qd = q.diff(t)

a1, a2 = l1 / 2, l2 / 2
I1, I2 = m1 * l1**2 / 12, m2 * l2**2 / 12
p1 = sp.Matrix([x + a1 * sp.sin(th1), a1 * sp.cos(th1)])
p2 = sp.Matrix([x + l1 * sp.sin(th1) + a2 * sp.sin(th2), l1 * sp.cos(th1) + a2 * sp.cos(th2)])
v1, v2 = p1.diff(t), p2.diff(t)

T = (M0 * qd[0] ** 2 + m1 * v1.dot(v1) + I1 * qd[1] ** 2 + m2 * v2.dot(v2) + I2 * qd[2] ** 2) / 2
V = m1 * g * p1[1] + m2 * g * p2[1]
L = T - V
euler_lagrange = sp.Matrix(
    [sp.diff(L.diff(qd[i]), t) - L.diff(q[i]) for i in range(3)]
) - sp.Matrix([F, 0, 0])

d1 = M0 + m1 + m2
d2 = m1 * a1 + m2 * l1
d3 = m2 * a2
d4 = m1 * l1**2 / 3 + m2 * l1**2
d5 = m2 * l1 * a2
d6 = m2 * l2**2 / 3
c12, s12 = sp.cos(th1 - th2), sp.sin(th1 - th2)

M = sp.Matrix(
    [
        [d1, d2 * sp.cos(th1), d3 * sp.cos(th2)],
        [d2 * sp.cos(th1), d4, d5 * c12],
        [d3 * sp.cos(th2), d5 * c12, d6],
    ]
)
C = sp.Matrix(
    [
        [0, -d2 * sp.sin(th1) * qd[1], -d3 * sp.sin(th2) * qd[2]],
        [0, 0, d5 * s12 * qd[2]],
        [0, -d5 * s12 * qd[1], 0],
    ]
)
G = sp.Matrix([0, -d2 * g * sp.sin(th1), -d3 * g * sp.sin(th2)])

residual = sp.simplify(sp.expand_trig(euler_lagrange - (M * q.diff(t, 2) + C * qd + G - sp.Matrix([F, 0, 0]))))
print("Euler-Lagrange minus manipulator form:", list(residual))
S = sp.simplify(M.diff(t) - 2 * C)
print("Mdot - 2C skew-symmetric:", sp.simplify(S + S.T) == sp.zeros(3))

# Upright linearization, nominal parameters.
nominal = {M0: 1.5, m1: 0.5, m2: 0.5, l1: 0.5, l2: 0.75, g: 9.81}
M_up = np.array(M.subs({th1: 0, th2: 0}).subs(nominal), dtype=float)
Gq = np.diag([0.0, -float(d2.subs(nominal) * nominal[g]), -float(d3.subs(nominal) * nominal[g])])
M_inv = np.linalg.inv(M_up)
A = np.block([[np.zeros((3, 3)), np.eye(3)], [-M_inv @ Gq, np.zeros((3, 3))]])
B = np.vstack([np.zeros((3, 1)), M_inv[:, [0]]])

np.set_printoptions(precision=5, suppress=True)
print("A =\n", A)
print("B =", B.ravel())
print("eig(A) =", np.sort(np.linalg.eigvals(A).real))
