% =====================================================================
% Parágrafos prontos para o artigo: Opção 2 (100 gerações, max_evaluations = 1e9)
% Gerado automaticamente por G-AnaliseEnxuta.py. Referências novas em referencias_novas.bib.
% =====================================================================

% ---------- Sec. 3 (métodos), configuração do Operon (R2-Q2.9) ----------
\paragraph{Number of generations.}
In pyoperon a run stops when either the maximum number of generations or the budget of objective-function evaluations
(\texttt{max\_evaluations}, default $10^6$) is reached. Because every individual is refined by Levenberg--Marquardt local
optimization, which consumes evaluations, the default budget ends a run after only 6--12 generations. We therefore raised the budget
to $10^9$, so that the number of generations is the effective stopping criterion, and chose it from a validation curve
(Fig.~\ref{fig:generations}): we trained all fourteen estimators of the mean/standard-deviation/covariance set with 25, 50, 100 and 200 generations and computed the out-of-sample $R^2$ on
the LHS cells of the validation set. The mean validation $R^2$ rises from 0.495 (25 generations) to 0.503 (50) and 0.529 (100),
and does not increase further at 200 generations (0.529; individual changes between $-0.035$ and $+0.023$), while the
training time roughly doubles with each doubling of the number of generations. We therefore adopt 100 generations for all estimators.

% ---------- Sec. 3 (métodos), covariância (R1-10, R2-Q3.6) ----------
\paragraph{Covariance regularization.}
The fourteen estimators are trained independently, so the predicted $\Sigma(\mathbf{X})$ is not guaranteed to be positive definite.
Before sampling, every predicted matrix is symmetrized and its eigenvalues are floored at $10^{-8}$; this correction is needed for
73.0\% of the validation galaxies, and the implied correlation exceeds unity in absolute value for
53.4\% of them for the H$\alpha$--H$\beta$ pair.
We report these fractions as a diagnostic of the independent-estimator approach and discuss a positive-definite (Cholesky)
parameterization as the natural remedy in Sect.~\ref{sec:discussion}.

% ---------- Sec. 3.6 (métodos), estatísticas (R2-Q2.6, R2-Q3.1, R2-Q8.1) ----------
\paragraph{Two-sample statistics in the BPT plane.}
We compare the validation set and the generated samples in the
$(\log[\mathrm{NII}]/\mathrm{H}\alpha,\log[\mathrm{OIII}]/\mathrm{H}\beta)$ plane with four complementary statistics.
(i) The energy distance \citep{Szekely2004,SzekelyRizzo2013},
$\mathcal{E} = 2\,\mathbb{E}\lVert\mathbf{x}-\mathbf{y}\rVert - \mathbb{E}\lVert\mathbf{x}-\mathbf{x}'\rVert - \mathbb{E}\lVert\mathbf{y}-\mathbf{y}'\rVert$,
estimated on random sub-samples of 1000 points per cloud, which vanishes if and only if the two distributions coincide.
(ii) The first-order Wasserstein (earth mover's) distance $W_1$ with Euclidean ground cost \citep{Rubner2000,Villani2009}, computed
exactly by linear programming on sub-samples of 250 points per cloud.
(iii) The two-dimensional Kolmogorov--Smirnov distance $D_{\mathrm{KS}}$ \citep{Peacock1983,Fasano1987}, the largest difference between the
fractions of the two samples in any of the four quadrants defined by any data point, on sub-samples of 2000 points.
(iv) The Kullback--Leibler divergence $D_{\mathrm{KL}}(P_{\mathrm{val}}\Vert Q_{\mathrm{gen}})$ between two-dimensional histograms of
$100\times100$ bins over $[-2,1]\times[-1.5,1.4]$, with a floor of $10^{-9}$ added to empty bins.

% ---------- Sec. 3.6, variabilidade e escala de referência (R2-Q3.2, R1-9, R2-Q3.1) ----------
\paragraph{Monte Carlo variability and a split-half reference scale.}
Because the generated cloud is itself random, each statistic is computed over $N=200$ independent realizations of the conditional
normal model, each drawn with its own pseudo-random seed, and we quote the mean $\pm$ standard deviation over realizations;
the figures show the realization with the median KS-2D distance rather than the best one. To give these numbers a scale, in each
realization we split the validation set at random into two halves $A$ and $B$ and compute the same statistics between $A$ and $B$
\citep[a resampling approach in the spirit of][]{Efron1993}; this is the value expected for a perfect generator, since $B$ is an
independent draw of real data. We also compare $A$ with the generated samples of the complementary galaxies $B$, so that model and
reference are evaluated with identical sample sizes, which matters because some statistics (notably the histogram-based $D_{\mathrm{KL}}$)
depend on the sample size. We summarize the comparison by
$z=(\tilde{s}_{\mathrm{model}}-\bar{s}_{\mathrm{null}})/\sigma_{\mathrm{null}}$, the median model statistic minus the mean reference
statistic in units of the reference standard deviation; $z\approx0$ would indicate a generated cloud as close to the validation set as
an independent half of the real data.

% ---------- Sec. 3.6, testes de permutação (R2-Q3.1) ----------
\paragraph{Permutation tests.}
For the energy and Wasserstein statistics we also report permutation $p$-values, obtained by shuffling the validation/generated labels
199 times and computing $p=(b+1)/(m+1)$, where $b$ is the number of permuted statistics at least as large as the observed one
and $m$ the number of permutations \citep{PhipsonSmyth2010}. These tests are run on 10 realizations and for
sub-sample sizes $n\in\{250, 500, 1000\}$ (energy) and $n\in\{250\}$ (Wasserstein); each $p$-value is
reported individually and $p$-values are never averaged. Since failing to reject $H_0$ does not establish equivalence, and any
systematic difference becomes detectable for large enough $n$, the $p$-values are interpreted jointly with the effect sizes and with the
split-half reference scale above.

% ---------- Sec. 3.6, marginais (R2-Q3.3) ----------
\paragraph{One-dimensional marginals.}
For each emission line we use the unbinned two-sample Kolmogorov--Smirnov statistic and the two-sample $\chi^2$ for
binned data, $\chi^2=\sum_i \left(\sqrt{S/R}\,R_i-\sqrt{R/S}\,S_i\right)^2/(R_i+S_i)$ \citep[][Sect.~14.3]{NumericalRecipes2007}, where $R_i$
and $S_i$ are the observed and generated counts in bin $i$, $R$ and $S$ their totals, the sum runs over all bins with $R_i+S_i>0$
(100 equal-width bins spanning the pooled range, so that no tail is discarded), and the number of degrees of freedom $\nu$ is the number of
such bins minus one.

% ---------- Sec. 4 (resultados): números desta opção ----------
\paragraph{Results.}
Over 200 realizations, the generated and validation clouds in the BPT plane give
$\mathcal{E}=0.0030 \pm 0.0012$, $W_1=0.1041 \pm 0.0127$, $D_{\mathrm{KS}}=0.1058 \pm 0.0092$ and $D_{\mathrm{KL}}=0.6182 \pm 0.0163$
(mean $\pm$ standard deviation). For two independent halves of the validation set the same statistics are
$\mathcal{E}=-0.0001 \pm 0.0006$, $W_1=0.0764 \pm 0.0115$, $D_{\mathrm{KS}}=0.0399 \pm 0.0089$ and $D_{\mathrm{KL}}=0.5347 \pm 0.0192$,
while the model evaluated at the same sample size gives
$\mathcal{E}=0.0032 \pm 0.0013$, $W_1=0.1021 \pm 0.0130$, $D_{\mathrm{KS}}=0.1069 \pm 0.0096$ and $D_{\mathrm{KL}}=0.8954 \pm 0.0291$,
that is, $z=5$, 2, 8 and 19 for $\mathcal{E}$, $W_1$, $D_{\mathrm{KS}}$ and $D_{\mathrm{KL}}$.
The permutation $p$-values of the energy test range over 0.015--0.295 ($n=250$; 2/10 rejections), 0.010--0.195 ($n=500$; 5/10 rejections), 0.005--0.035 ($n=1000$; 10/10 rejections), and those of the Wasserstein test over 0.005--0.185 ($n=250$; 5/10 rejections).
For the marginals of [NII], H$\alpha$, [OIII] and H$\beta$ we obtain $D_{\mathrm{KS}}=0.018, 0.023, 0.042, 0.019$ and $\chi^2/\nu=2.1, 3.8, 12.2, 3.0$
(means over realizations; $\nu+1\approx95$ non-empty bins).
