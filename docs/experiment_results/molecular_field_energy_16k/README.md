# Conditional NodeField energy diagnostic

Exact training scaler signature verified. 207 distinct valid candidates on 36 conditions. Lower conditional energy should imply lower actual descriptor error.

Mean within-condition Spearman energy vs relative descriptor error: 0.5171.
Lowest energy candidate: raw L2 0.3993, cosine 0.8952.
Raw-descriptor-best candidate: raw L2 0.3008, cosine 0.9268.
Mean candidate: raw L2 0.4531, cosine 0.8799.
The diagnostic does not train a ranker on these held-out conditions. Energy is only compared within each conditioning vector.
