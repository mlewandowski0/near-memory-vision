"""Hello, Cereals: the most naive event camera, on the 60 x 60 array (Python, simulator).
Each processor (PE) owns one pixel and keeps the previous frame; where |new - prev| > T it reports an
event: 1 = ON (brighter), 3 = OFF (darker), 0 = none.
Run: PYTHONPATH=simulation python examples/hello_cereals/python/events.py"""
import numpy as np
from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator

T = 32
b = KernelBuilder("events")

prev = b.reg("prev", 9, address=0)    # a register names bit planes: prev is planes 0-8, least-significant first
new, d, mag, test = (b.reg(name, 9) for name in ("new", "d", "mag", "test"))   # 9 bits: d is -255..255
event = b.reg("event", 8)

b.setp()                                         # every PE takes part
b.movi(new, 0).load_u8(new.view(0, 8))           # read the new frame (one bit plane per LDG)
b.mov(d, new).sub(d, prev)                       # d = new - prev, bit-serial: 9 planes, 9 steps
b.abs(mag, d).movi(test, T).sub(test, mag)       # test = T - |d| is negative where the pixel changed
b.movi(event, 0).mov(event.view(0, 1), test.view(8, 1))   # bit 0: changed (the sign plane of test)
b.mov(event.view(1, 1), d.view(8, 1)).and_(event.view(1, 1), event.view(0, 1))   # bit 1: changed and darker
b.store_u8(event)                                # write the event byte out (one bit plane per STG)
b.mov(prev, new)                                 # remember this frame
kernel = b.build()

y, x = np.mgrid[:60, :60]                        # a bright 10 x 10 square moving 2 pixels a frame
frames = [np.where((10 + 2 * t <= x) & (x < 20 + 2 * t) & (20 <= y) & (y < 30), 200, 50) for t in range(4)]
soc = SocSimulator(SocConfig(fabric=FabricConfig.deployed_kv260()))
ok = True
for t, frame in enumerate(frames):
    soc.send(frame)
    run = soc.run(kernel)
    events = soc.receive()
    if t > 0:                                    # frame 0 only fills prev: it has nothing to compare with
        diff = frame - frames[t - 1]
        ok &= np.array_equal(events, np.where(diff > T, 1, np.where(diff < -T, 3, 0)))

for row in events[18:32, 8:32]:                  # the last frame's events: + ON, - OFF
    print("".join(".+?-"[e] for e in row))

print(f"{run.cycles} cycles per frame\n{'PASS' if ok else 'FAIL'}")
