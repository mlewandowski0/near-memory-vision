# Hello, Cereals: two tutorial programs

Two small programs show how the array is programmed: a frame-differencing event camera and Conway's Game of Life. Each exists in Python, on the simulator, and in C++, on the host simulator and the KV260, with the same instructions word for word and the same reference check.
{: .lead }

The folder is [`examples/hello_cereals/`](../../examples/hello_cereals/README.md). Its README is the
tutorial: the mental model, how to run each version and the expected output.

| Program | Python | C++ |
|---|---|---|
| **events**: each pixel keeps the previous frame and reports ON or OFF where the brightness changed by more than T | [`events.py`](../../examples/hello_cereals/python/events.py) | [`events.cpp`](../../examples/hello_cereals/cpp/events.cpp) |
| **life**: 30 generations on the 60 × 60 array without leaving it | [`life.py`](../../examples/hello_cereals/python/life.py) | [`life.cpp`](../../examples/hello_cereals/cpp/life.cpp) |

The whole event camera, in the Python API:

```python
b.setp()                                         # every PE takes part
b.movi(new, 0).load_u8(new.view(0, 8))           # read the new frame (one bit plane per LDG)
b.mov(d, new).sub(d, prev)                       # d = new - prev, bit-serial: 9 planes, 9 steps
b.abs(mag, d).movi(test, T).sub(test, mag)       # test = T - |d| is negative where the pixel changed
b.movi(event, 0).mov(event.view(0, 1), test.view(8, 1))   # bit 0: changed (the sign plane of test)
b.mov(event.view(1, 1), d.view(8, 1)).and_(event.view(1, 1), event.view(0, 1))   # bit 1: changed and darker
b.store_u8(event)                                # write the event byte out (one bit plane per STG)
b.mov(prev, new)                                 # remember this frame
```

Run them from the repository root:

```bash
PYTHONPATH=simulation python examples/hello_cereals/python/events.py
PYTHONPATH=simulation python examples/hello_cereals/python/life.py
make -C examples/hello_cereals/cpp check                          # the C++ versions on the host simulator
printf '%s\n' "$PW" | examples/hello_cereals/cpp/run_board.sh     # the C++ versions on a KV260
```

The board script follows [Looking after a KV260](../board_care.md) from the first health check to the last.
