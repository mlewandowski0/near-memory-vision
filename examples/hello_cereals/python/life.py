"""Hello, Cereals: Conway's Game of Life on the 60 x 60 array, one cell per PE (Python, simulator).
The start goes in once, the cells stay in the array for G generations (one kernel each) and come out
once. NEWS moves shift in zeros at the array border, so cells outside it are dead.
Run: PYTHONPATH=simulation python examples/hello_cereals/python/life.py"""
import numpy as np
from cereals import NEWS_DIR, FabricConfig, KernelBuilder, SocConfig, SocSimulator

G = 30
b = KernelBuilder("load")
cells = b.reg("cells", 1, address=0)             # one bit plane: each PE's cell, the same address in every kernel
load = b.setp().load_u8(cells).build()           # LDG: bit 0 of the input frame

b = KernelBuilder("generation")
cells = b.reg("cells", 1, address=0)
count, below, above, beside = (b.reg(name, 4) for name in ("count", "below", "above", "beside"))   # 4-bit numbers
b.setp().movi(count, 0).movi(below, 0).movi(above, 0).movi(beside, 0)
b.news(below.view(0, 1), cells, NEWS_DIR.NORTH)  # every cell moves one PE north: each PE now holds the one below
b.news(above.view(0, 1), cells, NEWS_DIR.SOUTH)
b.add(count, below).add(count, above)
for row in (above.view(0, 1), cells, below.view(0, 1)):   # left and right of each row: diagonals are two moves
    for direction in (NEWS_DIR.EAST, NEWS_DIR.WEST):
        b.news(beside.view(0, 1), row, direction).add(count, beside)
# Born with 3 neighbours, survives with 2 or 3: alive next <=> (count | alive) == 3. OR, XOR 3, test for 0:
b.or_(count.view(0, 1), cells).xori(count, 3)
b.movi(cells, 1).predicate_from(count, 0).or_predicate(count, 1).or_predicate(count, 2).or_predicate(count, 3)
generation = b.movi(cells, 0).setp().build()     # only PEs whose predicate is set write: those cells die

b = KernelBuilder("store")
cells, out = b.reg("cells", 1, address=0), b.reg("out", 8)
store = b.setp().movi(out, 0).mov(out.view(0, 1), cells).store_u8(out).build()   # a whole byte: 0 or 1

start = np.zeros((60, 60), np.uint8)
start[2:5, 2:5] = [[1, 1, 1], [1, 0, 0], [0, 1, 0]]       # a glider, flying north-west into the corner
start[12:15, 34:37] = [[0, 1, 1], [1, 1, 0], [0, 1, 0]]   # an R-pentomino
soc = SocSimulator(SocConfig(fabric=FabricConfig.deployed_kv260()))
soc.send(start)
soc.run(load)
for _ in range(G):
    run = soc.run(generation)
soc.run(store)
final = soc.receive()

expected = start                                 # NumPy reference, with dead cells beyond the border
for _ in range(G):
    padded = np.pad(expected, 1)
    n = sum(padded[dy:dy + 60, dx:dx + 60] for dy in range(3) for dx in range(3)) - expected
    expected = ((n == 3) | (expected & (n == 2))).astype(np.uint8)
for row in final[:20]:                           # the top 20 rows; the rest is empty
    print("".join(".#"[c] for c in row))
print(f"{final.sum()} live cells after {G} generations; one generation takes {run.cycles} cycles")
print("PASS" if np.array_equal(final, expected) else "FAIL")
