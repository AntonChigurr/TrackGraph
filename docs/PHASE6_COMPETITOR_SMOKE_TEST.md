# External competitor smoke test

**EXECUTED.** FASTrack's MIT repository was cloned independently at revision `e12fd3305394a115e321be12ad8562aee8121f1b` under ignored `build/external/fastrack`. The original Linux x86-64 shared object, 18,728-element geometry bundle and connection table ran on WSL Ubuntu with system glibc, libstdc++ and libgomp. No neural checkpoint or paid resources were needed. The upstream wrapper requires NumPy and pandas. An independent standard-library ctypes adapter uses the same ABI and does not edit or recompile upstream code. A 90 s timeout and two OpenMP threads bounded the run.

The exposed simulated event event000001071 provided hits and cells. The original full-event run handled 100,813 hits and 554,623 cells. Native inference was 0.315 s and adapter wall time 2.883 s. A first four-layer run with sparse original hit IDs aborted with `free(): invalid next size (normal)`. The unchanged native library ran successfully after adapting hit and cell IDs to a contiguous 1-based input range and remapping the output. The subset had 23,943 hits and 331,186 cells. Native inference was 0.133 s and adapter wall time 1.266 s.

| Input and evaluation | Weighted score | Tracking efficiency | Fake rate |
|---|---:|---:|---:|
| Full detector input and full detector evaluation | 0.81678 | 72.34% | 13.94% |
| Full detector input projected to the barrel | 0.77691 | 78.37% | 24.46% |
| Four barrel layers input and evaluation | 0.53066 | 46.66% | 10.77% |
| TrackGraph fixed M2 on the same four layers | 0.40794 | 42.61% | 64.98% |

The projection uses additional detector information. The restricted input result has the same selected hits and Phase 2 barrel matching rule. FASTrack additionally reads cell measurements and uses its own bundled geometry and detector configuration, so this is a single-event smoke comparison with differing observables, preparation and runtime environments. The full-detector result is reported separately. Truth was read only by the independent scorer. Inspecting Mikado's public combinatorial implementation and HEPTv2's public paper and repository supported the choice of FASTrack as an immediately executable CPU baseline. [Source and license](https://github.com/demelian/fastrack) · [Mikado family](https://github.com/sgorbuno/TrackML_CombinatorialTracker) · [HEPTv2](https://github.com/Graph-COM/HEPTv2) · [Scores](../results/phase6/competitor.json)

From Windows, isolate native side effects under the external work directory. After preparing the dense barrel adapter input, run the submission through its original library:

```powershell
wsl --cd /mnt/c/Research/TrackGraph/build/external -- env OMP_NUM_THREADS=2 timeout 90s python3 ../../experiments/phase6/fastrack_smoke.py fastrack/submission barrel fastrack-barrel.csv
```
