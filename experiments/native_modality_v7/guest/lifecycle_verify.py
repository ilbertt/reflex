"""A forensic fixture for a generated-age PIT deadline; no neural inference in this fixture."""
from . import Guest, OBSERVE, OPEN_V7


def fixture(revision, age):
    # Return (queue age >= target, cost, age == cost, target). Include new fields
    # 10 and 11. The controller supplies an observation but no timer delay.
    return [[1,revision],[2,2,7],[2,1,age],[2,5,2,1],[2,2,11],[2,2,10],
            [2,3,4,5],[3,3,4,6,2],[4,101],[4,102],[5]]


def verify_lifecycle(image):
    commands=[]
    with Guest(image,abi=7) as g:
        catalog=g.step([6])
        assert catalog[:2]==(0,7) and catalog[-1]==0
        assert tuple(catalog[2:-1])==tuple(v for k in range(1,8) for v in (100+k,k,k))
        unbound=(0,)*11
        assert g.decide(unbound)==(False,0,False,-1)
        fields=(3,8,2,1,5,6,11,0,1,9,13)
        for packet in fixture(0,68):
            response=g.step(packet)
            assert response[0]==0, (packet,response)
            commands.append((packet,response))
        before=g.inspect()
        result=g.observe(fields)
        assert tuple(result[:4])==(False,13,False,68) and result[4]>0
        handle,event=g.wait_event()
        assert handle==result[4] and event[:8]==(1,57,1,1,13,0,68,68)
        after=g.inspect()
        assert after["evaluations"]==before["evaluations"]+2
        assert after["timer_events"]==1 and after["idle_halts"]>before["idle_halts"]
        assert g.command(OPEN_V7)==(2,)
        assert g.observe((*fields[:6],69,*fields[7:]))==(True,13,False,68,0)
        assert g.observe(unbound)==(False,0,False,-1,0)
        assert g.command(OBSERVE,(*fields[:6],-1,*fields[7:]))==(1,)
        # A later edit can install a semantically poor but well-typed graph.
        for packet in fixture(1,62000):
            response=g.step(packet)
            assert response[0]==0
            commands.append((packet,response))
        assert g.command(OBSERVE,fields)==(5,)
        assert g.inspect()["timer_events"]==1
        return dict(provenance="offline native ABI fixture",commands=commands,fields=fields,
                    initial_result=result,event=event,before=before,after=after,
                    oversized_timer_status=5)
