# Targeted literature review

[Phase 6 mechanism comparison](docs/PHASE6_SEED_RECOVERY.md) covers ACTS seeding and CKF, learned seed classification, Exa.TrkX, GNN4ITk Walkthrough, Mikado, FASTrack and iterative CMS reconstruction.

[Phase 5 literature and novelty matrix](docs/PHASE5_LITERATURE_AND_NOVELTY.md) compares uncertainty-aware branching, allocated search, resource-efficient tracking and structured learning.

[Phase 4 targeted review](docs/PHASE4_LITERATURE_REVIEW.md) covers Exa.TrkX, GNN4ITk Walkthrough and ACORN, triplet tracking, grouped ranking, ACTS ambiguity resolution and object condensation.

The [TrackML organizers](https://sites.google.com/site/trackmlparticle/home) describe the accuracy and throughput phases. The [official challenge](https://www.kaggle.com/competitions/trackml-particle-identification) uses simulated collisions. Its [organizer utilities](https://github.com/LAL/trackml-library) document CSV structure and implement weighted bidirectional-majority scoring. The [organizer presentation](https://indico.stfc.ac.uk/event/46/attachments/184/273/TheTrackML_Seminar_RAL.pdf) distinguishes pixel and strip regions and describes a non-uniform field model. A single constant B therefore serves only the idealized helix derivation.

[Elabd et al. (2022)](https://doi.org/10.3389/fdata.2022.828666) use geometric slopes and intercepts to build graphs for edge-classification studies and show sensitivity to graph size and hardware resources. Their reported graph choices motivate the centre of the C++ sweep. TrackGraph's adjacency, unrestricted node input and scalar CPU performance are a distinct configuration.

[Ju et al. (2021)](https://arxiv.org/html/2103.06995) use learned embeddings and neighbourhood queries, then filtering, graph classification and track building. Candidate graph efficiency and purity influence later stages and graph volume affects memory and runtime. The [Exa.TrkX project](https://exatrkx.github.io/) and [pipeline documentation](https://hsf-reco-and-software-triggers.github.io/Tracking-ML-Exa.TrkX/) distinguish construction, classification and track-building stages. [ACTS](https://github.com/acts-project/acts) supplies a reference ecosystem for geometry, seeding and propagation. Triplet seeds can constrain curvature and longitudinal compatibility, while Phase 0 evaluates doublets under a narrower topology.
[Phase 1 targeted review](docs/PHASE1_TOPOLOGY_LITERATURE.md) covers module maps, ACTS triplet seeding, local motif link prediction, directed path homology, ordinary cut complexes and the distinction between collider TDA and hit association.
