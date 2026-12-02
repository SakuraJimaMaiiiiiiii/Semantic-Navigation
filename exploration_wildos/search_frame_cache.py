"""Reuse geometry exports within one mapper update; attributes stay live."""
from copy import deepcopy
import time


class SearchFrameRecords:
    def __init__(self):
        self.records={}
        self.hits=self.builds=0
        self.build_seconds=0.

    def attach(self, mapper):
        update,records=mapper.update,mapper.semantic_map_records
        def fresh(*args,**kwargs):
            self.records.clear()
            return update(*args,**kwargs)
        def snapshot(min_observations=1):
            key=int(min_observations)
            if key not in self.records:
                started=time.monotonic()
                value=records(min_observations)
                self.build_seconds+=time.monotonic()-started
                self.builds+=1
                if len(self.records)>=2:self.records.pop(next(iter(self.records)))
                self.records[key]=value  # The exporter creates this list; callers get a separate copy below.
            else:self.hits+=1
            return deepcopy(self.records[key])
        mapper.update=fresh
        mapper.semantic_map_records=snapshot
        mapper.search_frame_records=self

    def report(self):
        return dict(hits=self.hits,builds=self.builds,build_seconds=self.build_seconds)
