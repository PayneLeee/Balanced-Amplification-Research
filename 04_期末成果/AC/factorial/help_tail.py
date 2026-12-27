# Let the two short queues finish some not-yet-started trials from the long queues.
# The original batch skips completed results. Keep a buffer of at least 6 trials.
from batch import *
queues=json.load(open('reserve.json'))
def todo(i):
    for t in reversed(queues[i][-8:]):
        pending=[s for s in queues[i] if not Path('runs',s['key'],'result.json').exists()]
        if t not in pending or pending.index(t)<6 or Path('runs',t['key']).exists():continue
        yield t
if __name__=='__main__':run(todo(int(sys.argv[1])))
