# Mathematical note: nonadditive temporal verification

## Model and interpretation
Let x in [0,1]^8 denote confidence, left support, right support, neighboring proposal support on each side, same-track coherence, bridge agreement and the complement of contradiction. The original C=max_i min(L_i,R_i) and D=min(max_i L_i,max_i R_i)-C are retained. The nonadditive fusion replaces the additive part of the verifier. Four spatial/context nuisance covariates z remain in a separate unrestricted linear term.

The logit is b + gamma C_mu(x) + v^T z, gamma>=0. A normalized monotone capacity mu assigns a value to each subset of the eight criteria, with mu(empty)=0 and mu(N)=1. Its Mobius transform m is restricted to subsets of cardinality at most two, giving
C_mu(x)=sum_i m_i x_i+sum_{i<j} m_ij min(x_i,x_j).
m_ij=mu({i,j})-mu({i})-mu({j}) measures interaction within this model, not causal dependence. Positive interactions represent complementarity and negative interactions redundancy; the pair index and Shapley importance phi_i=m_i+0.5 sum_{j!=i} m_ij are derived after training.

## Constructive constraint representation
Use the known nonnegative singleton/minimum/maximum representation:
C_mu(x)=sum_i a_i x_i+sum_{i<j}[b_ij min(x_i,x_j)+c_ij max(x_i,x_j)]
with all a,b,c>=0 and their sum one. Since max(x,y)=x+y-min(x,y), canonical Mobius masses are
m_i=a_i+sum_{j!=i}c_ij,
m_ij=b_ij-c_ij.
They satisfy sum_i m_i+sum_{i<j}m_ij=1 and m_i+sum_{j!=i}min(0,m_ij)>=0. Conversely these inequalities and normalization imply a representation: take b_ij=max(m_ij,0), c_ij=max(-m_ij,0), a_i=m_i-sum_{j!=i}c_ij. This proves representability without explicit enumeration of 256 subsets. The implementation uses redundant nonnegative coefficients, then recovers canonical m. Learning uses convex bound-constrained regularized logistic loss with a free intercept and nuisance coefficients; gamma is the sum of nonnegative evidence coefficients. Normalize when gamma>0; zero evidence contribution otherwise.

## Deterministic stability (analytical, not an empirical safety claim)
All singleton/min/max terms are 1-Lipschitz under the sup norm, and their coefficients sum to one. Hence |C_mu(x)-C_mu(y)|<=||x-y||_infinity. With fixed nuisance covariates the logit difference is at most gamma ||x-y||_infinity and the logistic score difference at most gamma/4 ||x-y||_infinity. For componentwise interval bounds l<=x<=u, monotonicity yields exact extrema C_mu(l), C_mu(u) over the full rectangular uncertainty set. The bounds on underlying evidence are not statistically calibrated; no guarantee of physical detection or operational safety. The robust interval decision rule is not implemented/evaluated in this run.

## Prior art
Grabisch (1997), k-order additive discrete fuzzy measures: DOI 10.1016/S0165-0114(97)00168-1.
Fallah Tehrani, Cheng, Huellermeier (2011), Choquistic regression: DOI 10.2991/eusflat.2011.86.
Efficient learning of 2-additive Choquet classifiers (2012): DOI 10.1007/978-3-642-32378-2_2.
Neural representation and learning of hierarchical 2-additive Choquet integrals (IJCAI 2020): https://ijcai.org/Proceedings/2020/275.
Pedestrian detection under parallel feature fusion based on Choquet integral (2021): DOI 10.3390/sym13020250 (appearance descriptors, not our temporal residual-candidate verification).
Fuzzy logic approach to visual multi-object tracking (2018): DOI 10.1016/j.neucom.2017.11.060.
Correlation-compensated Choquet integration (Information Sciences, 2026): DOI 10.1016/j.ins.2026.123944.

These are established mathematical tools. The application-specific contribution, if supported by results, is nonadditive aggregation of the preceding same-track temporal evidence in residual detection verification, with a matched-FP comparison and interpretable interactions. Neither the integral nor the mathematical properties above are claimed novel. The source split, fixed comparison and limitations are specified in research/choquet_fusion/PROTOCOL.md. Original article and B7 unchanged.
