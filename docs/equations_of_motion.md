# Equations of Motion: Double Inverted Pendulum on a Cart

This document derives the nonlinear dynamics of a cart carrying two chained
uniform rods, puts them in manipulator form, linearizes about the upright
equilibrium, and checks controllability and observability. Every equation here
is implemented in `plant/` and verified by unit tests (see [Validation](#8-validation-hooks)).

## 1. System and coordinates

```
                 ● tip of link 2
                /
               /   link 2 (m₂, l₂)      θᵢ measured from vertical,
              /                         positive = leaning toward +x
             ○  joint 2
             |\
             | \   link 1 (m₁, l₁)
             |  \
             |θ₁ \
   F →  ┌─────────○─────┐
        │     cart M₀   │
        └──o─────────o──┘
   ─────────────────────────────── track
   |←—— x ——→|
```

- Generalized coordinates: $q = [x,\ \theta_1,\ \theta_2]^\top$.
  - $x$: cart position along the track.
  - $\theta_1$, $\theta_2$: **absolute** link angles from the vertical. Upright is $\theta = 0$, and a positive angle leans the link toward $+x$.
- Input: the horizontal force $F$ on the cart. The cart is the only actuated degree of freedom, so the system is **underactuated** (one input, three DOF).
- Links are uniform rods. Each centre of mass sits at $a_i = l_i/2$, and $I_i = m_i l_i^2 / 12$ is the inertia about that centre of mass.
- The $y$ axis points up and gravity is $-g\,\hat y$. No friction is modelled here; viscous cart friction $-b\dot x$ can be added to the right-hand side later.

Absolute angles keep the mass matrix simpler than relative (joint) angles.
Serial robot arms usually use relative angles instead; the structure of the
result is the same.

## 2. Kinematics

Centre-of-mass positions:

$$
p_1 = \begin{bmatrix} x + a_1 \sin\theta_1 \\ a_1 \cos\theta_1 \end{bmatrix},
\qquad
p_2 = \begin{bmatrix} x + l_1 \sin\theta_1 + a_2 \sin\theta_2 \\ l_1 \cos\theta_1 + a_2 \cos\theta_2 \end{bmatrix}
$$

Squared speeds. The identity $\cos\theta_1\cos\theta_2 + \sin\theta_1\sin\theta_2 = \cos(\theta_1-\theta_2)$ produces the coupling term:

$$
|\dot p_1|^2 = \dot x^2 + 2a_1\cos\theta_1\,\dot x\dot\theta_1 + a_1^2\dot\theta_1^2
$$

$$
|\dot p_2|^2 = \dot x^2 + l_1^2\dot\theta_1^2 + a_2^2\dot\theta_2^2
 + 2l_1\cos\theta_1\,\dot x\dot\theta_1 + 2a_2\cos\theta_2\,\dot x\dot\theta_2
 + 2l_1a_2\cos(\theta_1-\theta_2)\,\dot\theta_1\dot\theta_2
$$

## 3. Energy

$$
T = \tfrac12 M_0\dot x^2 + \sum_{i=1}^{2}\left(\tfrac12 m_i|\dot p_i|^2 + \tfrac12 I_i\dot\theta_i^2\right)
$$

$$
V = m_1 g\,a_1\cos\theta_1 + m_2 g\,(l_1\cos\theta_1 + a_2\cos\theta_2)
$$

The Lagrangian is $L = T - V$. The Euler–Lagrange equations are

$$
\frac{d}{dt}\frac{\partial L}{\partial \dot q_k} - \frac{\partial L}{\partial q_k} = \tau_k,
\qquad \tau = [F,\ 0,\ 0]^\top .
$$

### Grouped constants

Collecting parameters keeps the equations readable:

| Symbol | Definition | Meaning |
|---|---|---|
| $d_1$ | $M_0 + m_1 + m_2$ | total translating mass |
| $d_2$ | $m_1 a_1 + m_2 l_1$ | first moment of mass about pivot 1 |
| $d_3$ | $m_2 a_2$ | first moment of link 2 about joint 2 |
| $d_4$ | $m_1 l_1^2/3 + m_2 l_1^2$ | inertia of link 1 + payload about pivot 1 |
| $d_5$ | $m_2 l_1 a_2$ | link 1 ↔ link 2 coupling |
| $d_6$ | $m_2 l_2^2/3$ | inertia of link 2 about joint 2 |

(Note $m_1a_1^2 + I_1 = m_1l_1^2/3$ and $m_2a_2^2 + I_2 = m_2l_2^2/3$: the parallel-axis theorem.)

## 4. Deriving each row

### Row 1: cart ($x$)

$$
\frac{\partial T}{\partial \dot x} = d_1\dot x + d_2\cos\theta_1\,\dot\theta_1 + d_3\cos\theta_2\,\dot\theta_2,
\qquad \frac{\partial L}{\partial x} = 0
$$

$$
\boxed{d_1\ddot x + d_2\cos\theta_1\,\ddot\theta_1 + d_3\cos\theta_2\,\ddot\theta_2
 - d_2\sin\theta_1\,\dot\theta_1^2 - d_3\sin\theta_2\,\dot\theta_2^2 = F}
$$

### Row 2: link 1 ($\theta_1$)

$$
\frac{\partial T}{\partial \dot\theta_1} = d_2\cos\theta_1\,\dot x + d_4\dot\theta_1 + d_5\cos(\theta_1-\theta_2)\,\dot\theta_2
$$

$$
\frac{\partial T}{\partial \theta_1} = -d_2\sin\theta_1\,\dot x\dot\theta_1 - d_5\sin(\theta_1-\theta_2)\,\dot\theta_1\dot\theta_2,
\qquad
\frac{\partial V}{\partial \theta_1} = -d_2 g\sin\theta_1
$$

The $\dot x\dot\theta_1$ terms cancel, and so do the $\dot\theta_1\dot\theta_2$ terms:

$$
\boxed{d_2\cos\theta_1\,\ddot x + d_4\ddot\theta_1 + d_5\cos(\theta_1-\theta_2)\,\ddot\theta_2
 + d_5\sin(\theta_1-\theta_2)\,\dot\theta_2^2 - d_2 g\sin\theta_1 = 0}
$$

### Row 3: link 2 ($\theta_2$), step by step

Momentum conjugate to $\theta_2$:

$$
\frac{\partial T}{\partial \dot\theta_2} = d_3\cos\theta_2\,\dot x + d_5\cos(\theta_1-\theta_2)\,\dot\theta_1 + d_6\dot\theta_2
$$

Its time derivative, using the product rule on both cosines:

$$
\frac{d}{dt}\frac{\partial T}{\partial \dot\theta_2} =
d_3\cos\theta_2\,\ddot x - d_3\sin\theta_2\,\dot x\dot\theta_2
+ d_5\cos(\theta_1-\theta_2)\,\ddot\theta_1 - d_5\sin(\theta_1-\theta_2)(\dot\theta_1-\dot\theta_2)\dot\theta_1
+ d_6\ddot\theta_2
$$

Explicit $\theta_2$ dependence:

$$
\frac{\partial T}{\partial \theta_2} = -d_3\sin\theta_2\,\dot x\dot\theta_2 + d_5\sin(\theta_1-\theta_2)\,\dot\theta_1\dot\theta_2,
\qquad
\frac{\partial V}{\partial \theta_2} = -d_3 g\sin\theta_2
$$

Assemble $\frac{d}{dt}\frac{\partial T}{\partial\dot\theta_2} - \frac{\partial T}{\partial\theta_2} + \frac{\partial V}{\partial\theta_2} = 0$:
- The $\dot x\dot\theta_2$ terms cancel.
- The $+d_5\sin(\theta_1-\theta_2)\dot\theta_1\dot\theta_2$ from expanding $(\dot\theta_1-\dot\theta_2)\dot\theta_1$ cancels the one from $\partial T/\partial\theta_2$.

$$
\boxed{d_3\cos\theta_2\,\ddot x + d_5\cos(\theta_1-\theta_2)\,\ddot\theta_1 + d_6\ddot\theta_2
 - d_5\sin(\theta_1-\theta_2)\,\dot\theta_1^2 - d_3 g\sin\theta_2 = 0}
$$

**Physical reading.** Link 2 is a rod on a moving base (the tip of link 1). Each base
acceleration torques link 2 through its component perpendicular to link 2:

| Base acceleration | Direction | Perpendicular part | Term |
|---|---|---|---|
| cart $\ddot x$ | horizontal | $\cos\theta_2$ | $d_3\cos\theta_2\,\ddot x$ |
| tangential $l_1\ddot\theta_1$ | ⟂ link 1 | $\cos(\theta_1-\theta_2)$ | $d_5\cos(\theta_1-\theta_2)\,\ddot\theta_1$ |
| centripetal $l_1\dot\theta_1^2$ | along link 1, toward pivot | $\sin(\theta_1-\theta_2)$ | $-d_5\sin(\theta_1-\theta_2)\,\dot\theta_1^2$ |
| gravity $g$ | down | $\sin\theta_2$ | $-d_3 g\sin\theta_2$ |

## 5. Manipulator form

$$
M(q)\,\ddot q + C(q,\dot q)\,\dot q + G(q) = B\,F, \qquad B = [1,\ 0,\ 0]^\top
$$

$$
M(q) = \begin{bmatrix}
d_1 & d_2\cos\theta_1 & d_3\cos\theta_2 \\
d_2\cos\theta_1 & d_4 & d_5\cos(\theta_1-\theta_2) \\
d_3\cos\theta_2 & d_5\cos(\theta_1-\theta_2) & d_6
\end{bmatrix}
$$

$$
C(q,\dot q) = \begin{bmatrix}
0 & -d_2\sin\theta_1\,\dot\theta_1 & -d_3\sin\theta_2\,\dot\theta_2 \\
0 & 0 & d_5\sin(\theta_1-\theta_2)\,\dot\theta_2 \\
0 & -d_5\sin(\theta_1-\theta_2)\,\dot\theta_1 & 0
\end{bmatrix},
\qquad
G(q) = \begin{bmatrix} 0 \\ -d_2 g\sin\theta_1 \\ -d_3 g\sin\theta_2 \end{bmatrix}
$$

Properties used later:
- $M(q)$ is symmetric positive definite for every $q$. Solve $M\ddot q = \text{rhs}$ with a Cholesky/LDLᵀ factorization; never form $M^{-1}$.
- $C$ is not unique; only $C\dot q$ is fixed by the physics. This $C$ is the Christoffel-symbol choice, so $\dot M - 2C$ is **skew-symmetric**. Passivity-based and energy-based (swing-up) controllers depend on that property.
- $G = \nabla_q V$. The minus signs make gravity destabilizing about upright.
- Total energy $E = T + V = \tfrac12\dot q^\top M(q)\dot q + V(q)$ is conserved when $F = 0$.

## 6. Linearization about upright

State: $s = [q;\ \dot q] = [x,\ \theta_1,\ \theta_2,\ \dot x,\ \dot\theta_1,\ \dot\theta_2]^\top$.
Equilibrium: $s^* = 0$, $F^* = 0$.

At the equilibrium:
- $C\dot q$ is quadratic in velocity, so it has zero first-order contribution.
- $M(q) \to M_0 = M(0)$, which is constant.
- $G(q) \approx G_q\,q$ with $G_q = \operatorname{diag}(0,\ -d_2 g,\ -d_3 g)$.

$$
\dot s = A s + B_s F, \qquad
A = \begin{bmatrix} 0 & I_3 \\ -M_0^{-1}G_q & 0 \end{bmatrix}, \qquad
B_s = \begin{bmatrix} 0 \\ M_0^{-1} e_1 \end{bmatrix}
$$

### Nominal parameters

| Parameter | Value |
|---|---|
| $M_0$ (cart) | 1.5 kg |
| $m_1,\ l_1$ | 0.5 kg, 0.5 m |
| $m_2,\ l_2$ | 0.5 kg, 0.75 m |
| $g$ | 9.81 m/s² |

The resulting constants are $d = [2.5,\ 0.375,\ 0.1875,\ 0.1\overline{6},\ 0.09375,\ 0.09375]$.

$$
M_0 = \begin{bmatrix} 2.5 & 0.375 & 0.1875 \\ 0.375 & 0.1667 & 0.09375 \\ 0.1875 & 0.09375 & 0.09375 \end{bmatrix}
$$

Lower half of $A$ (acceleration rows, acting on $q$) and of $B_s$:

$$
\begin{bmatrix}\ddot x\\ \ddot\theta_1\\ \ddot\theta_2\end{bmatrix} =
\begin{bmatrix} 0 & -5.758 & 0.640 \\ 0 & 65.258 & -26.871 \\ 0 & -53.742 & 45.211 \end{bmatrix} q
+ \begin{bmatrix} 0.6087 \\ -1.5652 \\ 0.3478 \end{bmatrix} F
$$

### Open-loop poles

$$
\lambda(A) = \{0,\ 0,\ \pm 3.99,\ \pm 9.72\}\ \text{rad/s}
$$

| Pole | Mode | Eigenvector shape $[x,\theta_1,\theta_2]$ | Doubling time |
|---|---|---|---|
| $0,\ 0$ | cart rigid-body (double integrator) | n/a | n/a |
| $+3.99$ | slow: links fall together | $[-0.16,\ 0.54,\ 1]$ | 174 ms |
| $+9.72$ | fast: links fold into a zig-zag | $[0.06,\ -0.92,\ 1]$ | 71 ms |

**Design consequence.** The fast mode doubles in about 71 ms, so the control
loop must run far faster than that. We target a 1 kHz control/simulation rate
and treat sensor latency of more than a few milliseconds as a first-order
robustness issue.

## 7. Controllability and observability

**Controllability.** $\operatorname{rank}[B_s,\ AB_s,\ \dots,\ A^5B_s] = 6$, so the system is controllable.
The condition number is about $3.7\times10^4$, which means some state directions
(mainly the fast mode) are expensive to steer. Expect high-gain LQR designs to hit the force limit.

**Observability** of $(A, C)$ for candidate sensor sets:

| Measured outputs | Rank | Observable? |
|---|---|---|
| $x$ | 6 | yes |
| $\theta_1$ | 4 | no |
| $\theta_2$ | 4 | no |
| $\theta_1,\ \theta_2$ | 4 | no |
| $x,\ \theta_1,\ \theta_2$ | 6 | yes |

Angles alone cannot recover $x$ or $\dot x$: translating the whole system sideways
leaves the dynamics unchanged, which leaves a 2-dimensional unobservable subspace.

**Chosen sensor model:** three encoders measuring $y = [x,\ \theta_1,\ \theta_2]^\top$.
The velocities $\dot x$, $\dot\theta_1$, $\dot\theta_2$ are estimated by the observer (Luenberger or Kalman).

## 8. Validation hooks

These identities become unit tests for the C++ plant:

1. **Energy conservation.** With $F = 0$ and no friction, $E(t)$ under RK4 stays constant within integrator tolerance.
2. **Linearization.** The analytic $A$, $B_s$ match a central finite-difference Jacobian of the nonlinear $\dot s = f(s, F)$ at $s^* = 0$.
3. **Mass matrix.** $M(q)$ is symmetric positive definite on random samples of $q$.
4. **Skew symmetry.** $z^\top(\dot M - 2C)z = 0$ for random $q$, $\dot q$, $z$.
5. **Poles.** $\operatorname{eig}(A)$ matches the table above for the nominal parameters.
