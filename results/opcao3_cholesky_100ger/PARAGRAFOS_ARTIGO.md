% =====================================================================
% Parágrafos prontos para o artigo: Opção 3 (Cholesky + 100 gerações)
% Gerado automaticamente por G-AnaliseEnxuta.py. Referências novas em referencias_novas.bib.
% =====================================================================

% ---------- Sec. 3 (métodos), configuração do Operon (R2-Q2.9) ----------
% Reescrito à mão com a curva da opção 3 (fig_curva_geracoes.png desta pasta; dados/curva_geracoes_cholesky.csv).
% O tempo de treino (dobra a cada dobra de gerações) vem do piloto da opção 2 (opcao2_100ger/dados/curva_geracoes.csv).
\paragraph{Number of generations.}
In pyoperon a run stops when either the maximum number of generations or the budget of objective-function evaluations
(\texttt{max\_evaluations}, default $10^6$) is reached. Because every individual is refined by Levenberg--Marquardt local
optimization, which consumes evaluations, the default budget ends a run after only 6--12 generations. We therefore raised the budget
to $10^9$, so that the number of generations is the effective stopping criterion (all runs below reached the requested number of
generations), and chose it from a validation curve (Fig.~\ref{fig:generations}): we trained the four mean estimators and the ten
Cholesky-factor estimators with 25, 50, 100 and 200 generations and computed the out-of-sample $R^2$ on the LHS cells of the
validation set. One estimator, $L_{\mathrm{H}\beta,[\mathrm{O\,III}]}$, has no predictive power at any number of generations
($R^2_{\rm val}=0.13$, $-0.19$, $0.01$ and $-0.55$) and is left out of the averages; the reason is discussed below
(\emph{Interpretation of the Cholesky factor}). For the remaining thirteen estimators the mean validation $R^2$ rises from 0.575
(25 generations) to 0.595 (50) and 0.603 (100), and does not improve at 200 generations (0.599): for the nine Cholesky-factor
estimators the mean change from 100 to 200 generations is $-0.006$, with gains of at most $+0.015$ in three estimators and losses of
up to $-0.033$ in six, while the training $R^2$ keeps increasing. The training time roughly doubles with each doubling of the number
of generations. We therefore adopt 100 generations for all estimators.

% ---------- Sec. 3 (métodos), covariância (R1-10, R2-Q3.6) ----------
\paragraph{Positive-definite covariance parameterization.}
Rather than regressing the six covariances and four standard deviations independently, which does not guarantee a valid covariance matrix,
we parameterize $\Sigma(\mathbf{X})$ through its Cholesky factor, $\Sigma(\mathbf{X}) = L(\mathbf{X})\,L(\mathbf{X})^{\top}$, with $L$ lower
triangular \citep{PinheiroBates1996}. In each LHS cell we compute the sample covariance (with the same $k-1$ normalization for all entries)
and its Cholesky factor; Operon then learns $\log L_{ii}(\mathbf{X})$ for the four diagonal terms, which enforces $L_{ii}>0$, and
$L_{ij}(\mathbf{X})$ ($i>j$) for the six off-diagonal terms, with the same configuration used for the means. Any output of the ten
estimators therefore yields a symmetric positive-definite $\Sigma(\mathbf{X})$, so no eigenvalue regularization is needed
(0\% of the matrices in the validation set require correction, compared with 59.1\% in the unconstrained parameterization),
and implied correlations are bounded by construction, $|\rho_{ij}|\le 1$.

% ---------- Sec. 3 ou 4, interpretabilidade do fator de Cholesky (R1-10, R2-Q3.6; antecipa crítica) ----------
% Fonte: dados/interpretabilidade_cholesky.py (.csv/.json). Inserido à mão: não regenerar com G-AnaliseEnxuta.py sem recolocar.
\paragraph{Interpretation of the Cholesky factor.}
The elements of $L$ keep a statistical meaning. With the lines ordered as ([N\,\textsc{ii}], H$\alpha$, [O\,\textsc{iii}], H$\beta$),
$L_{ii}$ is the standard deviation of line $i$ conditional on the preceding lines, and
$L_{ij}=\mathrm{Cov}(i,j\mid 1,\dots,j-1)/\sigma(j\mid 1,\dots,j-1)$ is a partial covariance.
Since $\log EW(\mathrm{H}\alpha)$ and $\log EW([\mathrm{N\,II}])$ are strongly correlated within a cell (median $\rho=0.84$),
H$\alpha$ conditional on [N\,\textsc{ii}] essentially traces the [N\,\textsc{ii}]/H$\alpha$ ratio (median correlation 0.93), so
$L_{[\mathrm{O\,III}],\mathrm{H}\alpha}$ measures how [O\,\textsc{iii}] co-varies with the horizontal BPT coordinate inside a cell:
across cells, the partial correlation $\rho([\mathrm{O\,III}],\mathrm{H}\alpha\mid[\mathrm{N\,II}])$ and the correlation between
[O\,\textsc{iii}] and $\log([\mathrm{N\,II}]/\mathrm{H}\alpha)$ have a Spearman coefficient of $-0.93$. This element therefore encodes
the local orientation of the BPT sequence. In the lowest stellar-mass tertile of the cells, [O\,\textsc{iii}] anti-correlates with
[N\,\textsc{ii}]/H$\alpha$ (median $\rho=-0.50$), as along the star-forming branch, whereas in the highest tertile the correlation
becomes positive ($+0.24$), as expected towards the composite and AGN regions; stellar mass is the input most correlated with this
element (Spearman $-0.62$). It is also the best-determined element: 97\% of its between-cell variance is signal rather than sampling
noise of the $k=100$ galaxies per cell (Fisher-$z$ estimate), and its estimator has the highest validation $R^2$ of the ten (0.76).
At the other end, $L_{\mathrm{H}\beta,[\mathrm{O\,III}]}$ describes the part of H$\beta$ left after conditioning on [N\,\textsc{ii}],
H$\alpha$ and [O\,\textsc{iii}], only 7\% of its variance, because H$\beta$ follows H$\alpha$ closely (partial $\rho=0.88$). Only
56\% of its between-cell variance is signal, which explains why its estimator has no predictive power ($R^2_{\rm val}\approx0$).
Its impact on $\Sigma$ is small: it accounts for 0.4\% of $\mathrm{Var}(\mathrm{H}\beta)$ and about 9\% of
$\mathrm{Cov}(\mathrm{H}\beta,[\mathrm{O\,III}])$ (medians over cells).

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
$\mathcal{E}=0.0027 \pm 0.0012$, $W_1=0.1006 \pm 0.0141$, $D_{\mathrm{KS}}=0.1110 \pm 0.0102$ and $D_{\mathrm{KL}}=0.5070 \pm 0.0108$
(mean $\pm$ standard deviation). For two independent halves of the validation set the same statistics are
$\mathcal{E}=-0.0001 \pm 0.0006$, $W_1=0.0764 \pm 0.0115$, $D_{\mathrm{KS}}=0.0399 \pm 0.0089$ and $D_{\mathrm{KL}}=0.5347 \pm 0.0192$,
while the model evaluated at the same sample size gives
$\mathcal{E}=0.0030 \pm 0.0012$, $W_1=0.0987 \pm 0.0132$, $D_{\mathrm{KS}}=0.1109 \pm 0.0100$ and $D_{\mathrm{KL}}=0.7762 \pm 0.0248$,
that is, $z=5$, 2, 8 and 13 for $\mathcal{E}$, $W_1$, $D_{\mathrm{KS}}$ and $D_{\mathrm{KL}}$.
The permutation $p$-values of the energy test range over 0.020--0.355 ($n=250$; 3/10 rejections), 0.010--0.195 ($n=500$; 5/10 rejections), 0.005--0.065 ($n=1000$; 9/10 rejections), and those of the Wasserstein test over 0.010--0.260 ($n=250$; 6/10 rejections).
For the marginals of [NII], H$\alpha$, [OIII] and H$\beta$ we obtain $D_{\mathrm{KS}}=0.022, 0.025, 0.045, 0.017$ and $\chi^2/\nu=2.2, 4.6, 12.5, 3.9$
(means over realizations; $\nu+1\approx93$ non-empty bins).
