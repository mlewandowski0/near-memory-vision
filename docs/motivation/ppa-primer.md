# Pixel-processor arrays in five minutes

A pixel-processor array (PPA) puts a tiny processor next to every pixel and drives all of them with one instruction stream. Programs are sequences of whole-image operations built from neighbour shifts, arithmetic and per-pixel conditions, and the output is whatever the program decides, not a fixed image.
{: .lead }

## One processor per pixel, one instruction stream

A PPA is a grid of processing elements (PEs), one per pixel of the image sensor. Every PE has a
photodiode, a few registers and a small arithmetic unit. A controller outside the grid broadcasts
one instruction at a time, and every PE executes it on its own data in the same clock cycle: single
instruction, multiple data (SIMD). Three mechanisms make this a useful vision computer:

- **Neighbour communication.** A PE can read a register of its north, east, south or west
  neighbour (NEWS). Applied to the whole grid, one such instruction shifts the image by one pixel.
  Filters, gradients and morphology are short sequences of shifts and additions.
- **Per-pixel conditions.** Each PE has a one-bit flag. An instruction can set it from a
  comparison, and later instructions only write where the flag is set. This is how a SIMD array
  makes data-dependent decisions without a separate program per pixel.
- **Global readout.** The controller can ask whether any PE has its flag set, count them, or read
  out a few values, so the program can return sparse results instead of a whole image.

Step through one. It finds horizontal edges: it subtracts every pixel's left neighbour from the pixel
and marks the places where the difference is large. The lower half shows what a programmer sees, one value
per pixel; the upper half shows the hardware doing it. Click any pixel, in either half, to follow its
processor.

--8<-- "docs/includes/widgets/toy.html"

The [first-kernel tutorial](../guide/first-kernel.md) writes the same kind of program in Cereals's Python API.

## SCAMP: what analogue PPAs have achieved

The most widely used PPAs are the SCAMP chips from the University of Manchester
[@dudek2005scamp; @SCAMP]. SCAMP-5 has 256 × 256 PEs. Each has a photodiode, six general-purpose
analogue registers and 13 one-bit registers, including the flag, and the array executes about ten
million instructions per second [@SCAMP; @Chen2018Scamp5dVS]. Its analogue registers hold values
comparable to signed 8-bit numbers, and its arithmetic is addition, subtraction and division by
two.

That is little hardware per pixel, yet researchers have built remarkable systems on it:

| Application | What runs inside the sensor |
|---|---|
| Visual odometry | camera motion from binary features at hundreds of frames per second [@Bose_2017_ICCV; @riku_bitvo] |
| CNNs on the sensor | binary convolutional networks classifying at thousands of frames per second [@Bose_2019_ICCV_camcnn; @bose2020fully] |
| Depth from focus | a focal sweep reduced to a sparse depth map [@martel_DFF] |
| Neural sensors | learned per-pixel exposure for HDR and high-speed video [@martel_neural_2020] |
| Gaze estimation | low-latency eye tracking [@Bose_gaze_tracking] |
| Silicon retina | configurable event-camera-like output [@lewandowski2026programmablesiliconretinapixel] |
| PixelRNN | a recurrent neural encoder whose state stays in the pixels [@So_2024_CVPR] |
| Feature tracking | Descriptor-in-Pixel: point features with per-pixel descriptors at over 3,000 frames per second, about 1 W, on SCAMP-7 [@Bose_2025_CVPR] |
| Feature matching | visual features generated and matched on the focal plane [@Zhang_2025_ICCV] |

Together they show that meaningful vision tasks can run entirely with local neighbour-to-neighbour
communication and SIMD processing, and that these should be key features of an efficient vision
architecture.

## Where analogue processing reaches its limits

The same designs also show what is hard:

- **Few registers per pixel.** Six analogue values and a few bits limit the state an algorithm can
  keep, and therefore the size and precision of the models it can run. The next page is about
  this.
- **Inexact arithmetic.** Analogue values drift and differ from device to device, so results are
  hard to reproduce bit for bit.
- **Slow input and output of arbitrary data.** SCAMP-5 can load binary and grey-level images from a
  host, but this path is described as relatively slow and meant for development and debugging
  [@Chen2018Scamp5dVS]. Loading model weights or coefficients every frame is impractical.
- **No multiplier.** Products are composed from additions and halvings.
- **Every design change is a new mixed-signal chip.** Exploring a different memory size or
  arithmetic unit means a tape-out.

## What Cereals keeps and what it changes

| | SCAMP-5 | Cereals |
|---|---|---|
| Execution | one instruction stream, all PEs in lock-step | the same |
| Neighbours | NEWS shifts | NEWS shifts, crossing patch borders invisibly |
| Conditions | FLAG register | a predicate bit per PE, saved and restored from memory |
| State per PE | 6 analogue + 13 one-bit registers | 1,024 bits of exact digital memory |
| Arithmetic | analogue add, subtract, halve | exact bit-serial arithmetic at any width from 1 to 32 bits |
| Multiplication | composed from additions | four shared int8 MAC lanes in every 6 × 6 patch |
| Global operations | readout of flags and values | exact reductions (sum, AND, OR, XOR) and broadcasts |
| Pixels per PE | exactly one | chosen by software, from 1/36 to many ([virtual patching](../architecture/virtual-patching.md)) |
| Input and output | slow debugging path | AXI streams and DMA from host memory |
| Changing the design | a new chip | parameters `(S, P, M, T)` in the RTL; a cheap FPGA board |

The prototype has no photodiodes: images arrive from memory. Cereals is the digital compute
fabric that a future stacked sensor would sit on.

Next: [the memory problem at the pixel](memory-problem.md).
