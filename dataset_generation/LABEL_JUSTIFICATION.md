# Mathematical justification of the fixed dataset labels

Scope: selected Mixed-B dataset release `fixed-bs-v1-n100000-s42-f0.7`, run [45904973899](https://github.com/FLjv77/Cascaded-SVM-for-Three-Qubit-Entanglement-Classification-/actions/runs/45904973899), generation commit `d8448acc7b8fba6ec75c76b83ba3ddf72cdc4158`. This is a source-code and mathematical audit, not a new independent test benchmark.

## Nested sets and binary targets

Let S, B, W, G denote the closed convex hulls of fully product pure states, product and biseparable pure states, zero-three-tangle pure states, and all physical three-qubit states, respectively. S ⊂ B ⊂ W ⊂ G. The exclusive classes are S, B minus S, W minus B and G minus W. A decomposition containing an entangled component does not establish exclusive membership.

| Classifier | Domain | Negative | Positive |
|---|---|---|---|
| B | B | S | B minus S |
| W | W | B | W minus B |
| GHZ | G | W | G minus W |

## Label audit against generate.py and fixed_datasets.py

| Generator | Target | Mathematical justification |
|---|---|---|
| sep, mixture([sep]) | S | Products of local density operators admit fully product pure decompositions; convex combinations preserve S. |
| bi | B minus S | A single-qubit density operator tensored with a two-qubit NPT state is separable across one cut; tracing out the single qubit leaves an entangled pair, impossible for an S state. Permutations preserve membership. The pair is accepted only if its partial transpose minimum eigenvalue is below -1e-8. |
| mixed_bi | B minus S | Convex combination of states separable across two or three distinct cuts guarantees B. Accept only if the final state is NPT across at least one cut (minimum eigenvalue below -1e-8); hence not S. This does not imply GME and does not require NPT on every cut. |
| w_pure | W minus B | All three single-excitation amplitudes are nonzero; every one-qubit reduced density operator has rank two and the pure three-tangle vanishes. |
| werner_w(label=0) | B | Standard W plus white noise below the published biseparability threshold ~0.4790, with margin 1e-4. |
| werner_w(label=1) | W minus B | Above the same threshold with margin 1e-4; the mixture remains in W because both W and I/8 belong to W. |
| w_negative | B | Products, bi states, their convex mixtures, or the below-threshold noisy W family. Exact exclusive subclass is not required. |
| pure_family(GHZ) | G minus W | Nonzero a,b in a|000>+b|111> give three-tangle 4|ab|² > 0. |
| ghz_w(label=0) | W | For epsilon > epsilon_c + 1e-8, the exact convex-roof three-tangle vanishes. No assertion about exclusion from B is necessary. |
| ghz_w(label=1) | G minus W | For epsilon < epsilon_c - 1e-8, the exact convex-roof three-tangle is positive. |
| ghz_negative | W | w_negative, w_positive, convex combinations thereof, or zero-three-tangle GHZ-W mixtures. Convexity ensures W membership. |

All common local unitary rotations preserve the nested classes. Generalized pure states use nonzero amplitudes; the noisy W and GHZ-W families specifically use standard symmetric vectors before common local rotations.

## Thresholds

W white noise: rho = alpha |W><W| + (1-alpha) I/8. The literature boundary is approximately 0.4790 (Jungnitsch et al., PRL 106, 190502, 2011; see also the algorithm paper arXiv:1203.5872, Sec. IV.B). The rounded boundary is separated by a 0.0001 margin in the code: negative alpha in [0,0.4789), positive alpha in [0.4791,1). The old 3/7 is not the W boundary.

GHZ-W: rho = (1-epsilon)|GHZ><GHZ| + epsilon|W><W|. Eltschka et al., NJP 10, 043014 (2008), Eqs. 13,24,28, use GHZ weight p=1-epsilon. For standard symmetric states p0=4*cuberoot(2)/(3+4*cuberoot(2)); epsilon_c=1-p0=3/(3+4*cuberoot(2)). The code excludes a margin of 1e-8 on either side. The earlier 0.708204 refers to reduced two-qubit PPT, not the global class boundary.

## What was actually verified

Each model has 100,000 samples, 50,000 per binary label. Selected B positives comprise 15,000 original tensor-product bi samples and 35,000 mixed-biseparable NPT samples. W and GHZ CSVs are unchanged from the corrected reference. During generation, features() checks Hermiticity, unit trace, positive semidefiniteness and real bounded Pauli expectations. The successful fixed-model workflow ran test_fixed.py, generated and verified the dataset archive, then independently restored and verified it before training. fixed_datasets.verify checks file hashes, paired labels, unchanged non-replaced B rows, and reconstructs every replaced B density matrix from the 63 Pauli features plus identity, checking physicality and NPT. These are implementation and certificate checks, not independent exhaustive separability tests for all rows.

## Manuscript wording

Convexity is used to guarantee membership in the lower nested set for negative samples, not membership in an exclusive difference solely from a chosen decomposition. For positive samples, exclusive membership follows from the family-specific mathematical criteria above. The new mixed-B construction explicitly combines convex membership with a non-full-separability certificate on the resulting state. The PPT criterion is used; higher-order DPS symmetric-extension SDP and PPT-mixture SDP were not run on the dataset. Do not claim otherwise.

## Limitations and remaining reviewer requests

This audit establishes the label logic under the stated constructions and published thresholds; the original historical CSVs are not audited here. Generation-family parameters and full decompositions are not persisted per row. The rounded W threshold uses a safety margin. Held-out accuracy on the same generated families is not an independent external benchmark. Independent assessment of existing OOD and post-noise labels remains necessary; no new family, new dataset or retraining is introduced in this phase.

## References

- Acín et al., PRL 87, 040401 (2001), https://doi.org/10.1103/PhysRevLett.87.040401
- Bruß, Characterizing Entanglement, https://arxiv.org/abs/quant-ph/0110078
- Peres, PRL 77, 1413 (1996), https://doi.org/10.1103/PhysRevLett.77.1413
- Horodecki et al., Phys. Lett. A 223, 1–8 (1996), https://doi.org/10.1016/S0375-9601(96)00706-2
- Jungnitsch et al., PRL 106, 190502 (2011), https://doi.org/10.1103/PhysRevLett.106.190502
- Algorithm for characterizing SLOCC classes of multiparticle entanglement, https://arxiv.org/abs/1203.5872
- Eltschka et al., NJP 10, 043014 (2008), https://doi.org/10.1088/1367-2630/10/4/043014
- Doherty et al., PRA 69, 022308 (2004), https://doi.org/10.1103/PhysRevA.69.022308 (context for separability hierarchy, not a claim of higher-order implementation).
