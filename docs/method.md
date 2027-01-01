# Two risk budgets for a fixed binary benchmark

All expectations below are over the draw, conditional on history and an arbitrary fixed vector of outcomes. We measure population variances with divisor $N$. For simple random sampling without replacement the variance of a mean of size $b$ is $F(N,b)V$ where

$$F(N,b)=\frac{N-b}{b(N-1)}.$$

This follows by summing the variances and covariances of sample inclusion indicators with first and second inclusion probabilities $b/N$ and $b(b-1)/(N(N-1))$. A constant population gives zero variance. With binary scores of mean $p$, $V=p(1-p)$.

## Uniform-draw Guard

Use four fixed buckets of $M=N/4$ tasks, ordered by historical success counts. Task ID breaks ties. Given the counts $k$ in a uniform sample of size $n$, estimate the full mean by a weighted sum of occupied bucket sample means. We consider nonnegative weights that depend only on the counts, permute with bucket names, sum to one and give empty buckets zero weight. This includes the plain mean. Every such rule is unbiased since sample means within occupied groups are conditionally unbiased and exchangeability gives $E w_g=1/4$.

Write $W$ for the average of the four population variances within buckets and $D$ for the population variance of the four bucket means. Then $V=W+D$. Conditioning on counts, the four samples are independent. The expected conditional variance is $AW$ by symmetry. The weight covariance has equal diagonal entries, uniform off-diagonals and zero row sums. On the three-dimensional space orthogonal to constants it acts by a common factor, its trace divided by three. Thus the variance of the conditional expectation is $BD$ with

$$A=E\sum_{g:k_g>0}w_g^2 F(M,k_g),\qquad
B=\frac{4}{3} E\sum_g (w_g-1/4)^2.$$

Both factors are sharp even for binary outcomes. Give all groups the same number of successes strictly between 0 and $M$ to isolate $A$. Make some groups all successes and the others all failures to isolate $B$. This also covers reversal of historical difficulty. We ask for $A\le F(N,b)$ and $B\le F(N,b)/4$. The second threshold is a design choice. It requires a 75% reduction of the between component, which can be arbitrarily small in absolute terms.

### Why the search returns a minimum

1. If $n\le b$, any sample-supported linear estimate has a vector of item weights with squared Euclidean norm at least $1/n$. Summing variance over the $N$ single-success outcome vectors gives $E\sum_i w_{\text{item},i}^2-1/N$. Plain sampling at $b$ attains $1/b-1/N$. A strict decrease in $B$ with no increase in $A$ improves each of these single-success cases because $D>0$, a contradiction.
2. At a fixed higher $n$, minimize $A+\lambda B$. It separates over count vectors. Dropping constants, the objective for each vector is a sum of $w_g^2$ times $F(M,k_g)+4\lambda/3$ over occupied groups. Cauchy–Schwarz gives weights proportional to the reciprocal coefficients.
3. At $\lambda=3/(4(M-1))$ the weights are $k_g/n$. Increasing the multiplier continuously moves them to equal weights among occupied groups. An equivalent parametrization is $w_g\propto k_g/(1+t(k_g-1))$ for $0\le t\le1$ on occupied groups. The relation is $4\lambda/3=(1+Mt/(1-t))/(M-1)$ for $t<1$. Comparing the two optimality inequalities for any two multipliers shows that $B$ cannot increase and $A$ cannot decrease along this path.
4. Equal occupied weights minimize $B$ pointwise. If they exceed the $A$ limit, continuity gives a boundary point via bisection starting from $A=F(N,n)$. At that point no other feasible weight rule can lower $B$ without lowering the weighted sum below its minimum. This gives the best achievable $B$ at each size. Ascending exhaustive search therefore finds the first feasible integer in the supported range. The linear blend ablation interpolates directly between raw and equal occupied weights. Its $A$ is convex along that segment.

The count law has mass $\prod_g {M\choose k_g}/{N\choose n}$. We enumerate only sorted quadruples, multiply by $4!/\prod_j m_j!$ for multiplicities of repeated counts, and normalize log masses after subtracting the largest. This costs $O(n^3)$ space and $O(48n^3)$ operations per candidate budget with 48 bisections. All bounds are numerical evaluations of finite sums in binary64. The predecessor ratio at the baseline itself follows from the trace argument.

## Frozen additive correction

For strict budget $n$, center each historical vector to obtain $a_j$. Choose a centered correction $x$ before sampling. The corrected estimate is the mean of $y_i-x_i$ on the sampled tasks. Its variance is $F(N,n)$ times the squared distance from centered $y$ to $x$, using mean squared norms. The excess coefficient over plain sampling is

$$\|x\|^2 - 2\langle x,y\rangle \le \|x\|^2 + \operatorname{mean}|x|.$$

Equality holds with $y_i=1[x_i<0]$ since $x$ sums to zero. The CLI exports this witness. A cap of zero forces $x=0$. A cap of 0.14 permits **additive** variance up to $0.14 F(N,n)$ in squared fraction units.

Minimize $\max_j\|a_j-x\|^2$ under this cap $c$. For simplex weights $q$ on the historical agents the weighted objective is a lower bound on the maximum. Its constrained minimizer is the projection of $z=\sum_j q_j a_j$ onto the centered cap set. For cap multiplier $\lambda$ and centering multiplier $2s$, coordinate minimization gives

$$x_i=\frac{\operatorname{soft}(z_i-s,\lambda/2)}{1+\lambda},\qquad
\operatorname{soft}(v,t)=\operatorname{sign}(v)\max(|v|-t,0).$$

An inner bisection sets the sum to zero. An outer bisection finds the cap boundary when active. The Lagrangian minimum

$$\sum_j q_j\|a_j\|^2-\lambda c-\frac{\operatorname{mean}[\operatorname{soft}(z_i-s,\lambda/2)^2]}{1+\lambda}$$

is a lower bound. The best feasible maximum supplies the upper bound. Pairwise dual ascent transfers mass from the lowest-loss active history to the highest-loss history. Projection is nonexpansive, bounding the directional derivative change by twice their mean squared distance per unit of mass. Stop at gap $10^{-8}$ or 2,000 steps. Inspect the reported gap when using a custom panel. The feasibility certificate remains meaningful with a gap.

## Inference and evaluation

The 95% equal-tail interval inverts the hypergeometric distribution of the raw hit count. For observed $h$ hits, the lower endpoint is the smallest population success count with upper-tail probability at least 0.025, using a conservative numerical tolerance. The upper endpoint follows by swapping hits and misses. The union bound controls total miscoverage. This interval estimates the finite score and does not use the weighted estimate for its center.

At average analytical MSE $R$, the smallest plain budget matching that mean error is the ceiling of $N\bar V/((N-1)R+\bar V)$ for positive $\bar V$, where $\bar V$ averages the per-agent population variances. This comparison uses observed panels. Reusing target outcomes to choose a rule or stopping after a favorable draw would change the sampling experiment.
