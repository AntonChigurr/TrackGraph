"""Reuse the verified Phase 7 FASTrack adapter with Phase 8 frozen paths."""
from experiments.phase7 import competitor
from trackgraph import phase8

competitor.p7.CONFIG=phase8.CONFIG
competitor.p7.STATE=phase8.STATE
competitor.p7.WORK=phase8.WORK
competitor.p7.OUT=phase8.OUT

if __name__=="__main__":
    competitor.main()
