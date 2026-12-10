# Dataset specification

TrackML contains simulated proton collision events. Each event has a filename stem event followed by nine decimal digits. Measurement coordinates and momentum truth are documented in the organizer release. The software preserves original unsigned 64-bit hit and particle IDs.

Phase 0.1 verified these ordered event headers against the first three development events of the locally supplied Kaggle Accuracy-phase training sample. Kaggle labels its sample subject to the competition rules. The organizer's separate Zenodo detector file carries its own CC BY 4.0 provenance. The repository distributes analysis code and aggregate measurements.

| File | Expected fields |
|---|---|
| hits | hit_id, x, y, z, volume_id, layer_id, module_id |
| truth | hit_id, particle_id, tx, ty, tz, tpx, tpy, tpz, weight |
| particles | particle_id, vx, vy, vz, px, py, pz, q, nhits |
| cells | hit_id, ch0, ch1, value |
| detectors | volume_id, layer_id, module_id, cx, cy, cz, nine rotation entries, sensor dimensions and pitch |

Position coordinates and module pitches use mm. Momenta use GeV/c. Truth particle ID 0 denotes noise and its hits remain in reconstruction. Module identity is (volume, layer, module). Truth joins to hits by hit ID and to particle properties by nonzero particle ID inside one event.

Official sources are the [Kaggle challenge](https://www.kaggle.com/competitions/trackml-particle-identification/data), [organizer library](https://github.com/LAL/trackml-library) and [organizer release](https://doi.org/10.5281/zenodo.4730167).

The [participant document](https://storage.googleapis.com/kaggle-forum-message-attachments/321278/9331/trackml-participant-document-particle-v1.0.pdf#page=12) defines units and weight normalization. The measured and true hit positions and production vertex are in mm. Truth momenta at hits and initial momenta at production are in GeV/c. Truth weights are dimensionless and should sum to approximately one within an event at the precision of the CSV.
