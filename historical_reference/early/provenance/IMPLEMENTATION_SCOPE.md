# What was and was not implemented

Executed code is original task-specific Python, using supplied frozen LightGCN embeddings and actual ownership/content inputs. New classifiers/regressors are XGBoost, not a new or fully reproduced graph/hypergraph architecture. LightGCN was not retrained. Reference-residual diffusion is not used in this new joint recommendation task.

Recent research contributes the action-level increment formulation, exposure budgeting and evaluation discipline; it does NOT establish novelty of individual components.

## Important restrictions
- Partner pairs are constructed opportunities, not observed friendships.
- There is no real solo experience, co-play experience, invitation acceptance, overlap, organic activity, or recommendation exposure label.
- User and game contexts are 6D random projections of supplied embeddings/content, not interpreted personality traits.
- Solo utility is an assumed calibration of LightGCN scores; all joint utility labels, willingness and actions are simulated.
- Every session has 16 preassigned disjoint pairs. We select game/action/budget, NOT global partner identities. No user can be invited twice within a session; no carryover or cross-session interference.
- Organic activities are already committed and unaffected by recommendations, an explicit simplifying assumption. Negative temporal crowd-out is not fully modeled.
- Joint probability is learned as one outcome head; separate individual acceptance heads are not fitted. User consent is not guaranteed by a model.
- Solo card response rates and organic/availability context are simulator-observable calibrated inputs. Real measurements would be required in deployment. Do not treat them as learned real behavioral probabilities.
- Point-prediction utility guard is not a statistically calibrated safety guarantee. It compares no-intervention outside utility, NOT per-person noninferiority against the individually optimal budget allocation.
- The simulator and structured predictor share a factorization, which can favor the structured method. Direct outcome regression, mechanism ablations, alternate solo calibration and distribution shifts expose but do not eliminate simulator design bias.
- SVGIC-inspired comparator uses a personal-plus-positive-social objective and our shared disjoint-pair solver, not the original SVGIC action universe/approximation algorithm.
- No CoCo/C3, ConfGR, NIRec, CFRR, MODE, E3IR, DiPS or DPR full reproduction. Standard DR/IPS/DM only.

## Run chronology
1. Created primary protocol and code, audited actual inputs, ran pilot heterogeneous seed17 for execution readiness.
2. Before first asymmetric world run, corrected directional simulator formula so it depends on observed features rather than an arbitrary role index. Float32 unit-test algebra tolerance corrected from 1e-12 to 3e-7 (observed algebra error ~1.2e-8).
3. Frozen primary code hash, ran all 6 worlds x3 seeds and 2 shifts x3 seeds; no test tuning.
4. Ran predeclared partner permutation control plus explicit additional exploratory factorization/action ablations (9 configs x3 worlds x3 seeds), and random tie-order tests.
5. Found many ties in clipped solo proxies. Before any new sensitivity results, froze a smooth sigmoid calibration, then reran every world/seed, not selected favorable subsets. Primary results retained unchanged.
6. Independent arithmetic and hash checks, portable replay, packaging.

## Environment limitations
CPU Linux, 4GiB container memory limit. GPU VRAM not measured. No new paid service/API/LLM agents. pip installation of DuckDB/PyArrow failed due network DNS; CSV/sparse NPZ pipeline actually executed. No Spark/DuckDB/Parquet performance claims.

## Assets and licenses
LightGCN checkpoint, graph data, ownership and catalog are derived from user-supplied project archives and remain subject to their original data/source licensing. No new license is granted over those inputs. Literature PDFs are not redistributed; URLs and reading notes only. No fonts are included. New example code is supplied for this course project with no warranty about real-world effectiveness.
