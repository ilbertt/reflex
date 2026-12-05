"""Blind exclusion of a coarse target or candidate topology."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json

@lru_cache(maxsize=16384)
def fingerprint(topology):
    return hashlib.sha256(('reflex-v13-topology-v1/'+topology).encode()).hexdigest()

class TopologyScreen:
    def __init__(self,path):
        self.blocked=set(json.loads(path.read_text()))
        assert self.blocked and all(len(v)==64 and int(v,16)>=0 for v in self.blocked)
        self.source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        self.removed=defaultdict(Counter)
        self.kept=defaultdict(set)

    def rejected(self,version,target,candidate):
        target_hit=fingerprint(target) in self.blocked
        candidate_hit=fingerprint(candidate) in self.blocked
        if not (target_hit or candidate_hit):return False
        reason='both' if target_hit and candidate_hit else 'target_only' if target_hit else 'candidate_only'
        self.removed[str(version)][reason]+=1
        return True

    def retain(self,part,target,candidate):
        self.kept[part+'_target'].add(fingerprint(target))
        self.kept[part+'_graph'].add(fingerprint(candidate))

    def report(self):
        assert not any(self.blocked & hashes for hashes in self.kept.values())
        return dict(blocklist_sha256=self.source_sha256,blocked_topologies=len(self.blocked),
                    removed_before_deduplication={k:dict(v) for k,v in self.removed.items()},
                    held_overlap_after_filtering=0,retained_topology_hashes={k:sorted(v) for k,v in self.kept.items()})
