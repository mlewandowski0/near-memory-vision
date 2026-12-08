---
title: Cereals
template: paper.html
hide:
  - navigation
  - toc
---

<section class="cs-sec cs-sec--hero" id="top">
  <div class="cs-wrap">
    <header class="cs-hero-header">
      <h1>Programmable, Near-Memory Pixel-Processor Array for On Sensor Computer Vision</h1>
      <p class="cs-hero-subtitle">
        A prototype digital pixel-processor array for near-memory computer vision running on an FPGA. Our goal is to provide a platform for developing near-memory computer vision algorithms: many previously published algorithms (for example, for SCAMP) can run directly on this array. Our design combines bit-serial processing with shared int8 MAC lanes, supporting classical tracking, dense optical flow, probabilistic depth inference, recurrent video encoders, CNNs, and vision transformers. It is 1.3× (Descriptor-in-Pixel) to 180× (PixelRNN) faster than competing near-memory platforms, and 1.23× faster than Jetson Nano (10 W) on average while spending 1.84× less above-idle energy. The design is open-source, with setup instructions in the <a href="https://github.com/mlewandowski0/near-memory-vision" target="_blank" rel="noopener">repository</a>; for more details or help, consult the repository or contact <a href="mailto:maciej.lewandowski@postgrad.manchester.ac.uk">Maciej Lewandowski</a> (main author).
      </p>
      <p class="cs-authors">
        <a href="mailto:maciej.lewandowski@postgrad.manchester.ac.uk">Maciej Lewandowski</a>,
        Nicholas Fry, Shinjeong Kim, Andrew J. Davison, Paul H. J. Kelly and Piotr Dudek
      </p>
      <p class="cs-affil">University of Manchester · Imperial College London</p>
      <div class="cs-btn-row">
        <a class="cs-btn cs-btn--primary" href="#workloads">Interactive Workloads</a>
        <a class="cs-btn" href="#results">Performance &amp; Comparisons</a>
        <a class="cs-btn" href="#how-it-works">How It Works</a>
        <a class="cs-btn" href="details.html">Technical Details &amp; Simulator</a>
        <a class="cs-btn" href="https://github.com/mlewandowski0/near-memory-vision" target="_blank" rel="noopener">GitHub</a>
      </div>
      <p class="cs-hero-note">
        All FPGA numbers measured end-to-end on Xilinx KV260 (249 USD board); 45 nm figures are post-layout estimates at 375 MHz (17.98 mm²).
      </p>
    </header>
  </div>
</section>

<section class="cs-sec" id="workloads">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>What Cereals Enables</h2>
      <p>
        Our design is a programmable fabric (in the style of SCAMP [@dudek2005scamp; @SCAMP; @bose_live_2023]) that allows running many different computer vision workloads. In the repository we have eight complete computer-vision workloads spanning classical, probabilistic, and neural algorithms. We show backward compatibility and competitive performance with approaches like SCAMP [@Chen2018Scamp5dVS], and show that our design allows running new workloads. Below we showcase some of these workloads — click on them to learn more:
      </p>
    </div>

    <div class="cs-ws" id="cs-ws">
      <div class="cs-ws__tabs" role="tablist" aria-label="Vision workloads running on Cereals">
        <button class="cs-ws__btn is-active" type="button" role="tab" aria-selected="true" data-wl="dip">
          <span class="cs-ws__btn-name">Point-Feature Detection &amp; Tracking</span>
          <span class="cs-ws__btn-sub">Descriptor-in-Pixel · 4,050 fps</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="pyrlk">
          <span class="cs-ws__btn-name">Optical Flow</span>
          <span class="cs-ws__btn-sub">PyrLK · 1,900 fps</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="gbp">
          <span class="cs-ws__btn-name">Depth Map</span>
          <span class="cs-ws__btn-sub">Depth from Focus algorithm · 658 maps/s</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="fvit">
          <span class="cs-ws__btn-name">Foveated Vision Transformer</span>
          <span class="cs-ws__btn-sub">fViT · 574–1,052 fps</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="pixelrnn">
          <span class="cs-ws__btn-name">Convolutional Recurrent Neural Network</span>
          <span class="cs-ws__btn-sub">PixelRNN · 34× vs. IMX500</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="cnns">
          <span class="cs-ws__btn-name">CNNs</span>
          <span class="cs-ws__btn-sub">MobileNet &amp; MNIST · 58× vs. RETINE</span>
        </button>
      </div>

      <div class="cs-ws__stage">

        <!-- 1. DIP -->
        <div class="cs-ws__pane" data-wl="dip">
          <figure class="cs-player" id="fig-dip">
            <video data-auto src="assets/showcase/dip_tracking.mp4" poster="assets/showcase/dip_tracking_poster.jpg" muted loop playsinline preload="metadata" aria-label="Descriptor-in-Pixel feature tracking"></video>
          </figure>
          <div class="cs-ws__meta">
            <div class="cs-ws__desc">
              <h3>Descriptor-in-Pixel (DIP) — 240 × 240 point-feature tracking</h3>
              <p>Tracks point features at 240 × 240 using virtual patching (<em>V</em> = 16 pixels per PE) [@Bose_2025_CVPR]. Each pixel updates an 8-bit local descriptor with bit-serial logic and neighbour shifts, retaining tracker state on-array between frames and emitting only sparse feature coordinates.</p>
              <p class="cs-ws__note">Full track history from birth over 512 frames using native DIP operands (<code>hyst=64</code>, <code>excl_r=7</code>, zero post-processing; 0.80 px median 60-frame error vs. ground truth). <a href="workloads/dip.html">Workload notes →</a></p>
            </div>
            <div class="cs-ws__stats">
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Throughput &amp; Latency</i>
                <b>4,050 fps (FPGA)</b>
                <span>0.25 ms/frame on KV260 · <b>7,775 fps</b> (0.13 ms) in 45 nm</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">vs. Baselines</i>
                <b>6.0× vs. Arm A53 ×4</b>
                <span>FPGA: 1.36× vs. Jetson Nano 10 W, 1.30× vs. SCAMP-7 · 45 nm: 1.30× vs. Orin 15 W, 2.50× vs. SCAMP-7</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Energy per Frame</i>
                <b>0.76 mJ (FPGA)</b>
                <span>3.3× less than A53 ×4, 1.8× less than Nano 10 W · <b>0.24 mJ</b> in 45 nm (2.4× less than Orin 15 W)</span>
              </div>
            </div>
          </div>
        </div>

        <!-- 2. PyrLK -->
        <div class="cs-ws__pane is-hidden" data-wl="pyrlk">
          <figure class="cs-player" id="fig-pyrlk">
            <video data-auto src="assets/showcase/pyrlk_flow.mp4" poster="assets/showcase/pyrlk_flow_poster.jpg" muted loop playsinline preload="none" aria-label="Pyramidal Lucas-Kanade optical flow"></video>
          </figure>
          <div class="cs-ws__meta">
            <div class="cs-ws__desc">
              <h3>Pyramidal Lucas–Kanade (PyrLK) — dense 60 × 60 optical flow</h3>
              <p>Computes dense optical flow from consecutive 180 × 180 frames (<em>V</em> = 9) across a three-level pyramid [@bouguet2001pyramidal]. Each PE accumulates 26-bit gradient products and solves its own 2 × 2 linear system on-array while keeping both the previous frame and 12-bit flow state resident in local memory.</p>
              <p class="cs-ws__note">Bit-exact 60 × 60 integer output (unmodified hardware spatial schedule + 1-bit on-array temporal state) on a 360° radial corridor flight vs. ground truth (0.058 px median EPE). <a href="workloads/pyrlk.html">Workload notes →</a></p>
            </div>
            <div class="cs-ws__stats">
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Throughput &amp; Latency</i>
                <b>1,900 fps (FPGA)</b>
                <span>0.53 ms/field on KV260 · <b>3,506 fps</b> (0.29 ms) in 45 nm</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">vs. Baselines</i>
                <b>1.67× vs. Nano 10 W</b>
                <span>FPGA: 3.45× vs. Arm A53 ×4 (1.81 ms) · 45 nm: 1.48× vs. Jetson Orin 15 W (0.42 ms)</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Energy per Field</i>
                <b>1.41 mJ (FPGA)</b>
                <span>2.1× less than Nano 10 W (3.00 mJ) · <b>0.29 mJ</b> in 45 nm (4.4× less than Orin 15 W)</span>
              </div>
            </div>
          </div>
        </div>

        <!-- 3. GBP-DFF -->
        <div class="cs-ws__pane is-hidden" data-wl="gbp">
          <figure class="cs-player" id="fig-gbp" data-chapters='[{"t":0.0,"label":"1. RGB focal sweep"},{"t":4.0,"label":"2. Scale 1: 10 × 10"},{"t":7.2,"label":"3. Scale 2: 60 × 60"},{"t":11.2,"label":"4. Scale 3: 120 × 120"},{"t":14.2,"label":"Final depth"}]'>
            <video data-auto src="assets/showcase/gbp_dff.mp4" poster="assets/showcase/gbp_dff_poster.jpg" muted loop playsinline preload="none" aria-label="Depth from focus with multi-resolution Gaussian belief propagation"></video>
          </figure>
          <div class="cs-ws__meta">
            <div class="cs-ws__desc">
              <h3>Depth from Focus with Gaussian Belief Propagation (GBP-DFF)</h3>
              <p>Reconstructs a dense 120 × 120 depth map from a 32-frame focal sweep [@martel_DFF; @lewandowski_inpainting_2026]. Each PE tracks its sharpest focal plane on the fly and inpaints textureless surfaces via multi-resolution Gaussian belief propagation [@Ortiz2021visualGBP]—dynamically switching virtual patching across 10 × 10 → 60 × 60 → 120 × 120 inside one program.</p>
              <p class="cs-ws__note">NYU Depth v2 scene at 120 × 120; final output matches KV260 hardware bit for bit. <a href="workloads/gbp-dff.html">Workload notes →</a></p>
            </div>
            <div class="cs-ws__stats">
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Throughput &amp; Latency</i>
                <b>658 maps/s (FPGA)</b>
                <span>1.52 ms/map on KV260 · <b>1,240 maps/s</b> (0.81 ms) in 45 nm</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">vs. Baselines</i>
                <b>3.5× vs. Arm A53 ×4</b>
                <span>FPGA vs. A53 ×4 (5.28 ms) · 45 nm: 1.72× vs. Jetson Nano 10 W, matches Orin 15 W (0.83 ms)</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Energy per Map</i>
                <b>4.66 mJ (FPGA)</b>
                <span>1.4× less than A53 ×4 &amp; Nano 10 W · <b>1.58 mJ</b> in 45 nm (1.6× less than Orin 15 W)</span>
              </div>
            </div>
          </div>
        </div>

        <!-- 4. fViT -->
        <div class="cs-ws__pane is-hidden" data-wl="fvit">
          <div class="cs-fvit-box" id="fig-fvit">
            <div class="cs-fvit-top">
              <div class="cs-fvit-ctrl">
                <span>Looped transformer passes:</span>
                <div class="cs-seg" id="cs-fvit-passes" role="group" aria-label="Number of looped transformer passes">
                  <button type="button" data-p="1">1</button>
                  <button type="button" data-p="2">2</button>
                  <button type="button" data-p="3">3 (fViT-3)</button>
                  <button type="button" data-p="4">4</button>
                  <button type="button" data-p="5">5</button>
                  <button type="button" class="is-active" data-p="6">6 (fViT-6)</button>
                </div>
              </div>
              <p class="cs-fvit-readout" id="cs-fvit-readout"></p>
            </div>
            <svg id="cs-fvit-pipe-svg" class="cs-svg-chart" viewBox="0 0 1000 175" role="img" aria-label="Foveated Vision Transformer dataflow on Cereals: 120x120 crop to 100 tokens mapped 1-to-1 onto 10x10 patches with looped Block A and Block B on 400 int8 MAC lanes emitting a 1.6 KB latent"></svg>
            <div class="cs-fvit-examples">
              <p class="cs-panel-label">Point-prompted segmentation examples <span>(strict int8 encoder crimson fill vs. float32 dashed blue contour · NYU Depth v2)</span></p>
              <img src="assets/showcase/fvit_seg_examples.png" alt="Four real point-prompted segmentation examples comparing Cereals strict int8 encoder masks against float32 contours on framed painting, window blinds, laundry basket, and recycling bin" loading="lazy">
            </div>
            <div class="cs-fvit-charts">
              <div>
                <p class="cs-panel-label">(a) Accuracy vs. looped passes <span>(int8 hardware vs. float32 · 16,997 crops)</span></p>
                <svg id="cs-fvit-acc-svg" class="cs-svg-chart" viewBox="0 0 490 250" role="img" aria-label="fViT COCO and SA-1B mIoU across 1 to 6 looped passes comparing exact int8 hardware against float32"></svg>
              </div>
              <div class="cs-fvit-charts__r">
                <div class="cs-fvit-chart-head">
                  <p class="cs-panel-label" style="margin:0">(b) Platform comparison <span>(selected pass budget)</span></p>
                  <div class="cs-seg" id="cs-fvit-metric" role="group" aria-label="fViT comparison metric">
                    <button type="button" class="is-active" data-m="mJ">Energy (mJ)</button>
                    <button type="button" data-m="ms">Time (ms)</button>
                  </div>
                </div>
                <svg id="cs-fvit-perf-svg" class="cs-svg-chart" viewBox="0 0 470 250" role="img" aria-label="fViT energy and latency across Arm A53, Jetson Nano, Jetson Orin, Cereals FPGA, and Cereals 45 nm"></svg>
              </div>
            </div>
          </div>
          <div class="cs-ws__meta">
            <div class="cs-ws__desc">
              <h3>Foveated Vision Transformer (fViT-3 &amp; fViT-6) — first transformer on a PPA</h3>
              <p>A quantised looped transformer encoder for point-prompted segmentation [@schmidt2025segment]: 100 foveated tokens are extracted on-array (+56 µs) and mapped 1-to-1 onto Cereals' 10 × 10 patches. Reusing just two weight sets (Block A once, Block B up to 5×; 82.9 KB total) keeps weights on-chip, runs matrix products on the 400 shared int8 MAC lanes (5.6× faster than bit-serial alone), and emits a 1.6 KB latent—27× smaller than the raw crop.</p>
              <p class="cs-ws__note">Exact integer verification: 0 mismatches across 74.3M operations; int8 hardware stays within 0.015–0.020 mIoU of float32 across 613 COCO and 16,384 SA-1B test crops. <a href="workloads/fvit.html">Workload notes →</a></p>
            </div>
            <div class="cs-ws__stats">
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Throughput &amp; Latency</i>
                <b>574 / 1,052 fps (FPGA)</b>
                <span>1.74 / 0.95 ms (fViT-6 / fViT-3) · <b>1,050 / 1,887 fps</b> (0.95 / 0.53 ms) in 45 nm</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">vs. Baselines</i>
                <b>1.73× vs. Arm A53 ×4</b>
                <span>FPGA matches Jetson Nano 10 W (1.74 ms) · 45 nm: 1.83× vs. Nano 10 W (Orin 15 W: 0.76 ms)</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Energy per Crop</i>
                <b>4.58 / 2.47 mJ (FPGA)</b>
                <span>1.75× less than Nano 10 W (8.02 mJ) · <b>0.84 / 0.53 mJ</b> in 45 nm (2.7× less than Orin 15 W)</span>
              </div>
            </div>
          </div>
        </div>

        <!-- 5. PixelRNN -->
        <div class="cs-ws__pane is-hidden" data-wl="pixelrnn">
          <div class="cs-pipe-box" id="fig-pixelrnn">
            <canvas id="cs-pipe-cv" width="1000" height="430" role="img" aria-label="Animated comparison of streaming 16 raw frames over an off-chip link versus encoding them inside the sensor and sending only a compact latent"></canvas>
            <div class="cs-pipe-controls">
              <button type="button" class="primary" id="cs-pipe-replay">Replay</button>
              <div>
                <label for="cs-pipe-link">Off-chip link</label>
                <select id="cs-pipe-link">
                  <option value="1">1 Gb/s</option>
                  <option value="2.5" selected>2.5 Gb/s (1 MIPI lane)</option>
                  <option value="10">10 Gb/s (4 lanes)</option>
                </select>
              </div>
              <div>
                <label for="cs-pipe-arr">Sensor array</label>
                <select id="cs-pipe-arr">
                  <option value="proto" selected>Fixed 60 × 60 array</option>
                  <option value="grow">Array scales with image</option>
                </select>
              </div>
              <div>
                <label for="cs-pipe-clk">Clock</label>
                <select id="cs-pipe-clk">
                  <option value="45nm" selected>375 MHz (45 nm model)</option>
                  <option value="fpga">200 MHz (FPGA prototype)</option>
                </select>
              </div>
            </div>
            <p class="cs-pipe-sum" id="cs-pipe-sum"></p>
            <div class="cs-chart-key">
              <span><i style="background:#1D4E89"></i>Cereals in-sensor encoder</span>
              <span><i style="background:#5A85B5"></i>MIPI off-chip link</span>
              <span><i style="background:#A62639"></i>Arm ×4 encoder</span>
              <span><i style="background:#9CA3AF"></i>Host decoder (same in both)</span>
            </div>
            <div class="cs-pipe-bars" id="cs-pipe-bars"></div>
          </div>
          <div class="cs-ws__meta">
            <div class="cs-ws__desc">
              <h3>PixelRNN — recurrent in-sensor video encoder (16 frames → 3.5 KB latent)</h3>
              <p>A binary convolutional recurrent encoder [@So_2024_CVPR] compresses 16 frames of lip-reading video inside the pixel array while keeping hidden state local in PE memory. Even the soft FPGA prototype beats Jetson AGX Orin (15 W) and runs 34× faster at 12.4× lower energy than Sony's IMX500.</p>
              <p class="cs-ws__note">Interactive link and resolution explorer above; click any resolution card (64²–512²) to inspect time-to-decision scaling. <a href="workloads/pixelrnn.html">Workload notes →</a></p>
            </div>
            <div class="cs-ws__stats">
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Throughput &amp; Latency</i>
                <b>3,218 seq/s (FPGA)</b>
                <span>0.31 ms per 16-frame clip (51k fps) · <b>5,531 seq/s</b> (0.18 ms) in 45 nm</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">vs. Baselines</i>
                <b>34× vs. IMX500</b>
                <span>FPGA: 180× vs. SCAMP-5, 1.71× vs. Nano 10 W, 1.19× vs. Orin 15 W · 45 nm: 2.05× vs. Orin 15 W</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Energy per Sequence</i>
                <b>0.72 mJ (FPGA)</b>
                <span>12.4× less than IMX500 (8.90 mJ), 2.4× less than Nano 10 W · <b>0.34 mJ</b> in 45 nm (2.8× less than Orin)</span>
              </div>
            </div>
          </div>
        </div>

        <!-- 6. CNNs -->
        <div class="cs-ws__pane is-hidden" data-wl="cnns">
          <div class="cs-cnn-grid">
            <div class="cs-cnn-box">
              <h4>MobileNet v1 (160 × 160 ImageNet)</h4>
              <p>Exercises both execution modes on a network larger than on-chip SRAM: high-resolution early layers run bit-serially while pointwise convolutions use the 400 shared int8 MAC lanes.</p>
              <div class="cs-cnn-nums">
                Top-1: 65.23% int8 (67.97% fp32)<br>
                FPGA: 14.8 ms (1.26× vs. Nano 10 W)<br>
                45 nm: 9.97 ms · IMX500: 4.80 ms (224²)
              </div>
            </div>
            <div class="cs-cnn-box">
              <h4>Two-Layer Ternary MNIST CNN</h4>
              <p>Reimplementation of the SCAMP-5 fully embedded digit classifier [@bose2020fully] (32 × 32 input, ternary weights), running purely on bit-serial PEs with zero analogue noise.</p>
              <div class="cs-cnn-nums">
                MNIST accuracy: 98.35%<br>
                FPGA: 66.6 µs (4.1× vs. SCAMP-5)<br>
                45 nm: 33.7 µs, 27.2 µJ (8.1× / 10× vs. SCAMP-5)
              </div>
            </div>
            <div class="cs-cnn-box">
              <h4>LeNet-5-like Digit CNN (RETINE)</h4>
              <p>Reimplementation of the CEA RETINE macro-pixel sensor CNN [@millet20195500] (24 × 24 input), exploiting Cereals' finer granularity and flexible bit widths.</p>
              <div class="cs-cnn-nums">
                MNIST accuracy: 98.73%<br>
                FPGA: 64.7 µs (58× vs. RETINE 3.77 ms)<br>
                45 nm: 32.8 µs, 25.3 µJ (115× vs. RETINE)
              </div>
            </div>
          </div>
          <div class="cs-ws__meta">
            <div class="cs-ws__desc">
              <h3>Convolutional Networks — comparing directly against SCAMP-5, RETINE &amp; IMX500</h3>
              <p>Standard feed-forward CNNs run on the same fabric without hardware changes: Cereals outperforms SCAMP-5 by 8.1× (10× lower energy) and CEA RETINE by 115× in 45 nm, while illustrating the honest efficiency advantage of fixed CNN silicon (IMX500) on large feed-forward MobileNet.</p>
            </div>
            <div class="cs-ws__stats">
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Throughput &amp; Latency</i>
                <b>15k fps digit CNNs</b>
                <span>65–67 µs FPGA / 33–34 µs (30k fps) 45 nm · MobileNet v1: 14.8 ms (68 fps) FPGA / 9.97 ms (100 fps) 45 nm</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">vs. Baselines</i>
                <b>8.1×–115× vs. PPAs</b>
                <span>45 nm vs. SCAMP-5 (272 µs) &amp; CEA RETINE (3.77 ms); FPGA 1.26× vs. Nano 10 W on MobileNet (IMX500: 4.8 ms)</span>
              </div>
              <div class="cs-ws__stat">
                <i class="cs-ws__stat-k">Energy per Inference</i>
                <b>25–27 µJ (45 nm)</b>
                <span>10× less than SCAMP-5 (272 µJ) on MNIST · MobileNet: 39.5 mJ FPGA (2× less than Nano 10 W), 5.6 mJ 45 nm chip</span>
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  </div>
</section>

<section class="cs-sec" id="results">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <h2>Performance &amp; Efficiency Gains</h2>
      <p>
        Across our six core workloads, the 45 nm Cereals system model outperforms Jetson AGX Orin (15 W) in geometric-mean latency while using 2.5×–6.8× less energy, and beats prior in-sensor PPA chips (SCAMP-5, SCAMP-7, CEA RETINE) by 2.5× to 310× on their published workloads.
      </p>
    </div>

    <div class="cs-kpi-strip">
      <div class="cs-kpi-item">
        <strong>4.8× / 4×</strong>
        <span>45 nm geomean speed-up &amp; above-idle energy reduction vs. Arm A53 ×4 (2.6× on soft FPGA)</span>
      </div>
      <div class="cs-kpi-item">
        <strong>2.5× – 115×</strong>
        <span>45 nm speed-up over SCAMP-7 (DIP), SCAMP-5 (MNIST CNN), and CEA RETINE (LeNet-5)</span>
      </div>
      <div class="cs-kpi-item">
        <strong>17.3×</strong>
        <span>faster &amp; 18× lower energy on CIFAR-10 by narrowing operands in software (16 → 2 bits)</span>
      </div>
      <div class="cs-kpi-item">
        <strong>5.6× for +5%</strong>
        <span>neural speed-up from 4 shared int8 MAC lanes per patch at 5% total die area</span>
      </div>
    </div>

    <div class="cs-results-stack">

      <!-- MAIN FIGURE: Unified comparison against Edge SoCs AND In-Sensor Chips (SCAMP-5, SCAMP-7, RETINE, IMX500) -->
      <div class="cs-card" id="fig-main">
        <div class="cs-card__head">
          <div>
            <h3 class="cs-card__title">Figure 1. Performance &amp; energy against edge processors and in-sensor chips</h3>
            <p class="cs-card__sub">Left: geometric mean across 6 core workloads vs. Arm A53 &amp; NVIDIA Jetson. Right: head-to-head speed-up against SCAMP-7, SCAMP-5, CEA RETINE, and Sony IMX500 on matched workloads.</p>
          </div>
          <div class="cs-seg" id="cs-teaser-mode" role="group" aria-label="Energy metric for left panel">
            <button type="button" class="is-active" data-mode="idle">Above idle</button>
            <button type="button" data-mode="total">Total energy</button>
          </div>
        </div>

        <div class="cs-mainfig-grid">
          <div>
            <p class="cs-panel-label">(a) vs. Edge CPUs &amp; GPUs <span>(6-workload geometric mean, A53 ×4 = 1.0)</span></p>
            <svg id="cs-teaser-svg" class="cs-svg-chart" viewBox="0 0 540 340" role="img" aria-label="Geometric-mean speed-up versus normalised energy per output across edge platforms"></svg>
          </div>
          <div class="cs-mainfig-right">
            <p class="cs-panel-label">(b) vs. In-Sensor Chips <span>(matched workload speed-up, log scale)</span></p>
            <svg id="cs-insensor-svg" class="cs-svg-chart" viewBox="0 0 540 340" role="img" aria-label="Speed-up of Cereals FPGA and 45 nm against SCAMP-7, SCAMP-5, CEA RETINE, and Sony IMX500"></svg>
          </div>
        </div>

        <div class="cs-chart-key">
          <span><i style="background:#1D4E89"></i>Cereals 45 nm* (375 MHz system model)</span>
          <span><i style="background:#A62639"></i>Cereals FPGA (KV260, 200 MHz measured)</span>
          <span><i style="background:#646A73"></i>Edge SoCs / In-sensor baselines</span>
        </div>
        <p class="cs-figcap" id="cs-teaser-cap"></p>
      </div>

      <!-- FIGURE 2: Per-workload comparison -->
      <div class="cs-card">
        <div class="cs-card__head">
          <div>
            <h3 class="cs-card__title">Figure 2. Per-workload breakdown across platforms</h3>
            <p class="cs-card__sub">Includes competing in-sensor chips where published/measured implementations exist (SCAMP-7 on DIP; SCAMP-5 &amp; Sony IMX500 on PixelRNN). Hover any bar for exact values.</p>
          </div>
          <div class="cs-seg" id="cs-bench-mode" role="group" aria-label="Per-workload metric">
            <button type="button" class="is-active" data-mode="speedup">Speed-up</button>
            <button type="button" data-mode="ms">Time (ms)</button>
            <button type="button" data-mode="mJ">Energy (mJ)</button>
          </div>
        </div>
        <svg id="cs-bench-svg" class="cs-svg-chart" viewBox="0 0 1020 340" role="img" aria-label="Per-workload speed-up, latency and energy comparison across edge SoCs, competing in-sensor chips, and Cereals"></svg>
        <div class="cs-chart-key">
          <span><i style="background:#9CA3AF"></i>A53 ×4</span>
          <span><i style="background:#6B7280"></i>Jetson Nano 10 W</span>
          <span><i style="background:#374151"></i>Jetson Orin 15 W</span>
          <span><i style="background:#B57614"></i>SCAMP-5 / SCAMP-7 (180 nm)</span>
          <span><i style="background:#2A7B76"></i>Sony IMX500</span>
          <span><i style="background:#A62639"></i>Cereals (FPGA, 200 MHz)</span>
          <span><i style="background:#E6EEF7;border:1.5px solid #1D4E89"></i>Cereals 45 nm* (375 MHz)</span>
        </div>
        <p class="cs-figcap">Bars with a diagonal break exceed the vertical axis ceiling (exact value printed above the bar). PyrLK, GBP-DFF, and fViT have no prior in-sensor PPA implementation. SCAMP-5/7 energies are published chip energies; IMX500 PixelRNN energy is measured module energy.</p>

        <details class="cs-details">
          <summary>Show full numerical tables (edge baselines + in-sensor chip comparisons)</summary>
          <div class="cs-tablewrap">
            <table class="cs-table">
              <thead>
                <tr>
                  <th>Workload</th>
                  <th class="r">A53 ×4</th>
                  <th class="r">Nano 10 W</th>
                  <th class="r">Orin 15 W</th>
                  <th class="r">Competing chip</th>
                  <th class="r">Cereals FPGA</th>
                  <th class="r">FPGA gain</th>
                  <th class="r">Cereals 45 nm*</th>
                </tr>
              </thead>
              <tbody id="cs-bench-tbody"></tbody>
            </table>
          </div>
          <div class="cs-tablewrap">
            <table class="cs-table">
              <thead>
                <tr>
                  <th>Workload</th>
                  <th>In-sensor chip</th>
                  <th class="r">Baseline time</th>
                  <th class="r">Cereals FPGA</th>
                  <th class="r">Cereals 45 nm*</th>
                  <th class="r">Energy note</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>DIP</strong> (240² vs. 256²)</td>
                  <td>SCAMP-7 (180 nm) [@Bose_2025_CVPR]</td>
                  <td class="r">0.321 ms</td>
                  <td class="r">0.247 ms (1.3×)</td>
                  <td class="r win">0.129 ms (2.5×)</td>
                  <td class="r">0.244 vs. 0.321 mJ</td>
                </tr>
                <tr>
                  <td><strong>PixelRNN</strong> (16 × 64²)</td>
                  <td>SCAMP-5 (180 nm) [@So_2024_CVPR]</td>
                  <td class="r">56.0 ms</td>
                  <td class="r">0.311 ms (180×)</td>
                  <td class="r win">0.181 ms (310×)</td>
                  <td class="r">0.34 vs. 28 mJ</td>
                </tr>
                <tr>
                  <td><strong>PixelRNN</strong> (16 × 64²)</td>
                  <td>Sony IMX500 (measured)</td>
                  <td class="r">10.48 ms</td>
                  <td class="r">0.311 ms (34×)</td>
                  <td class="r win">0.181 ms (58×)</td>
                  <td class="r">0.72 vs. 8.90 mJ (FPGA)</td>
                </tr>
                <tr>
                  <td><strong>MNIST CNN</strong> (ternary)</td>
                  <td>SCAMP-5 (180 nm) [@bose2020fully]</td>
                  <td class="r">272 µs</td>
                  <td class="r">66.6 µs (4.1×)</td>
                  <td class="r win">33.7 µs (8.1×)</td>
                  <td class="r">27 vs. 272 µJ (10× less)</td>
                </tr>
                <tr>
                  <td><strong>LeNet-5 CNN</strong> (24²)</td>
                  <td>CEA RETINE (130 nm) [@millet20195500]</td>
                  <td class="r">3,775 µs</td>
                  <td class="r">64.7 µs (58×)</td>
                  <td class="r win">32.8 µs (115×)</td>
                  <td class="r">RETINE power unreported</td>
                </tr>
                <tr>
                  <td><strong>MobileNet v1</strong> (160² vs. 224²)</td>
                  <td>Sony IMX500 [@eki2021cnn]</td>
                  <td class="r">4.80 ms</td>
                  <td class="r">14.8 ms (0.32×)</td>
                  <td class="r">9.97 ms (0.48×)</td>
                  <td class="r">IMX500 1.34 vs. 5.63 mJ (chip)</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p class="cs-figcap">*45 nm numbers are post-layout system estimates at 375 MHz (chip 0.66–0.77 W active, 56.9 mW idle, plus modelled sensor and Arm host; excludes external DRAM, board, and regulators). SCAMP-5/7 and RETINE use older 180 nm / 130 nm processes, so part of the absolute speed gap reflects process scaling alongside architectural improvements.</p>
        </details>
      </div>

    </div>
  </div>
</section>

<section class="cs-sec" id="how-it-works">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <h2>How It Works</h2>
      <p>
        Conventional vision pipelines copy every raw pixel off the sensor to DRAM and recompute from scratch on a power-hungry SoC; existing analogue PPAs keep state local but lack memory depth, precision control, and multipliers. Cereals unifies both worlds in one digital array.
      </p>
    </div>

    <div class="cs-prose-block" style="margin:0 0 24px">
      <p>
        Cereals tiles <strong>10 × 10 patches</strong>, each containing <strong>6 × 6 bit-serial processing elements</strong> (3,600 PEs total). Every PE owns <strong>1,024 one-bit local planes</strong> inside a transposed patch SRAM—deep enough to hold full multi-frame state, 26-bit optical-flow accumulators, or multiple virtual pixels—and shares <strong>four signed-int8 MAC lanes</strong> with its patch for dense matrix products. Software chooses both arithmetic precision (1 to 32+ bits) and pixel-to-PE mapping (virtual patching) per stage.
      </p>
    </div>

    <div class="cs-card" style="margin-bottom:24px" id="cs-sim-tabs">
      <div class="cs-card__head">
        <div>
          <h3 class="cs-card__title">Interactive edge-thresholding program — Ours vs. SCAMP</h3>
          <p class="cs-card__sub">Step through the exact same edge-detection, thresholding, and edge-counting program (<code>|I − west(I)| ≥ 24</code>, outputting <code>E</code> and counting the 54 edge pixels) on the same 18 × 18 image, comparing our digital bit-serial array against a SCAMP-style analogue PPA [@dudek2005scamp; @SCAMP; @bose_live_2023].</p>
        </div>
        <div class="cs-seg" id="cs-sim-mode" role="group" aria-label="Interactive simulator view">
          <button type="button" class="is-active" data-sim="cscm">Ours (Cereals)</button>
          <button type="button" data-sim="cstoy">SCAMP</button>
        </div>
      </div>

      <div class="cs-sim-compare">
        <div class="cs-sim-cmp-box cs-sim-cmp-box--ours">
          <div class="cs-sim-cmp-head">
            <strong>Ours (Cereals — digital bit-serial)</strong>
            <span class="cs-sim-cmp-cyc">69 compute+count cycles · 221 incl. I/O</span>
          </div>
          <p class="cs-sim-cmp-time">FPGA (200 MHz): <strong>0.35 µs</strong> compute+count (1.11 µs incl. LDG/STG) · 45 nm (375 MHz): <strong>0.18 µs</strong> (0.59 µs)</p>
          <p class="cs-sim-cmp-note">Streams 1 bit per cycle (more cycles), but clocks 10–37× faster, stays 100% bit-exact, and holds 1,024 bits/PE in local SRAM.</p>
        </div>
        <div class="cs-sim-cmp-box cs-sim-cmp-box--scamp">
          <div class="cs-sim-cmp-head">
            <strong>SCAMP (analogue PPA)</strong>
            <span class="cs-sim-cmp-cyc">11 clock cycles (7 SIMD steps)</span>
          </div>
          <p class="cs-sim-cmp-time">SCAMP-5 (10 MHz): <strong>1.10 µs</strong> · SCAMP-7 (20 MHz): <strong>0.55 µs</strong></p>
          <p class="cs-sim-cmp-note">Executes wide analogue ops in 1–3 cycles (fewer cycles), but clocks at 10–20 MHz with ~6–7 analogue registers and accumulates noise.</p>
        </div>
      </div>

      <div class="cs-sim-pane" data-sim="cscm">
        <div class="cs-sim" id="cscm" tabindex="-1">
          <div class="status" id="cscm-status"></div>
          <div class="controls">
            <button type="button" class="primary" id="cscm-run">Run</button>
            <button type="button" id="cscm-backi" title="Back to start of instruction">⏮ instr</button>
            <button type="button" id="cscm-back" title="Back one cycle (,)">‹ cycle</button>
            <button type="button" id="cscm-cycle" title="Forward one cycle (.)">cycle ›</button>
            <button type="button" id="cscm-instr" title="Forward to next instruction">instr ⏭</button>
            <button type="button" id="cscm-reset">Reset</button>
            <label for="cscm-speed">Speed</label>
            <select id="cscm-speed"><option value="4">slow</option><option value="30" selected>medium</option><option value="300">fast</option></select>
            <input type="range" id="cscm-time" min="0" max="1" value="0" aria-label="Cycle">
          </div>
          <div class="cs-cm-top">
            <div>
              <h4>Program (issue cycles)</h4>
              <ol class="prog" id="cscm-prog"></ol>
              <div class="check" id="cscm-check"></div>
            </div>
            <div>
              <h4>Array &amp; peripherals (click any PE to inspect)</h4>
              <div class="views" id="cscm-views" role="group" aria-label="Displayed register"></div>
              <canvas id="cscm-chip" width="560" height="560" tabindex="0" aria-label="The chip: sequencer, SIMD broadcast, 3 by 3 patches, buffers, and central reducer"></canvas>
            </div>
            <div>
              <h4 id="cscm-mem-title">Memory of the selected patch</h4>
              <canvas id="cscm-mem" width="460" height="450" aria-label="Patch memory: one row per SRAM bit-plane address (0 to 36), one column per PE"></canvas>
              <div class="legend">
                <span><i style="background:#F6C9A5"></i>word written</span>
                <span><i style="background:#C8DBF0"></i>words read</span>
                <span><i style="background:#111111"></i>bit = 1</span>
                <span><i style="border:2px solid #A62639"></i>selected PE</span>
              </div>
              <div class="pe" id="cscm-pe"></div>
            </div>
          </div>
        </div>
        <p class="cs-figcap"><strong>Ours (Cereals):</strong> live 3 × 3-patch (324-PE) array executing the 13-instruction bit-serial ISA kernel and transposed patch SRAM in lockstep (69 compute + reduce cycles; 221 cycles including <code>LDG</code>/<code>STG</code> frame transfers). Verified bit for bit against the Python simulator (54 edge pixels).</p>
      </div>

      <div class="cs-sim-pane is-hidden" data-sim="cstoy">
        <div class="cs-sim" id="cstoy">
          <div class="status" id="cstoy-status"></div>
          <div class="cs-toy-hw">
            <div>
              <h4>Hardware view: SCAMP-style array</h4>
              <canvas id="cstoy-chip" width="440" height="300" tabindex="0" aria-label="SCAMP-style PPA: a controller and 18 by 18 processing elements; click one to select it"></canvas>
            </div>
            <div>
              <h4 id="cstoy-pe-title">Hardware view: selected processing element</h4>
              <canvas id="cstoy-pe" width="460" height="300" role="img" aria-label="Inside the selected SCAMP-style processing element: photodiode, analogue registers, ALU, flag and neighbour links"></canvas>
            </div>
          </div>
          <h4 class="cs-toy-pv">Programmer view: one value per pixel</h4>
          <div class="cs-toy-grid">
            <div>
              <canvas id="cstoy-cv" width="396" height="396" tabindex="0" aria-label="18 by 18 processors; click one to inspect it"></canvas>
              <div class="controls">
                <button type="button" id="cstoy-back">Back</button>
                <button type="button" class="primary" id="cstoy-next">Next step</button>
                <span class="small" id="cstoy-shows"></span>
              </div>
            </div>
            <div>
              <h4>Program (SCAMP clock cycles)</h4>
              <ol class="prog" id="cstoy-prog"></ol>
              <div class="readout" id="cstoy-read"></div>
            </div>
          </div>
        </div>
        <p class="cs-figcap"><strong>SCAMP (analogue PPA):</strong> the same <code>|I − west(I)| ≥ 24</code> edge-thresholding and global count kernel (54 edge pixels) executes in 11 analogue clock cycles across 7 SIMD steps (~1.10 µs on SCAMP-5 at 10 MHz; ~0.55 µs on SCAMP-7 at 20 MHz).</p>
      </div>
    </div>

    <div class="cs-explorer" id="cs-explorer">
      <div class="cs-explorer__nav" role="tablist" aria-label="Core architectural ideas">
        <button class="cs-explorer__tab is-active" type="button" role="tab" aria-selected="true" data-concept="bitserial">
          <span class="cs-explorer__tab-k">01</span><span class="cs-explorer__tab-t">Bit-serial precision</span>
          <span class="cs-explorer__tab-d">Pay cycles strictly in proportion to operand width—from 1-bit masks to 26-bit sums.</span>
        </button>
        <button class="cs-explorer__tab" type="button" role="tab" aria-selected="false" data-concept="mac">
          <span class="cs-explorer__tab-k">02</span><span class="cs-explorer__tab-t">Shared int8 MAC lanes</span>
          <span class="cs-explorer__tab-d">Four MAC lanes per patch read transposed bit planes directly for CNNs and transformers.</span>
        </button>
        <button class="cs-explorer__tab" type="button" role="tab" aria-selected="false" data-concept="vpatch">
          <span class="cs-explorer__tab-k">03</span><span class="cs-explorer__tab-t">Virtual patching</span>
          <span class="cs-explorer__tab-d">Fold 120 × 120, 180 × 180, or 240 × 240 frames into PE memory in software.</span>
        </button>
        <button class="cs-explorer__tab" type="button" role="tab" aria-selected="false" data-concept="memory">
          <span class="cs-explorer__tab-k">04</span><span class="cs-explorer__tab-t">In-pixel memory</span>
          <span class="cs-explorer__tab-d">Keep recurrent state, descriptors, and prior frames resident beside the pixels.</span>
        </button>
      </div>

      <div class="cs-explorer__stage">
        <figure class="cs-player" data-concept="bitserial" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"One PE memory"},{"t":1.5,"label":"MOV (8 cycles)"},{"t":16.5,"label":"9-bit SUB (9 cycles)"},{"t":36.0,"label":"MOVP predicate"},{"t":40.0,"label":"31 cycles across 3,600 PEs"}]'>
          <video data-auto src="assets/showcase/x_bit_serial.mp4" poster="assets/showcase/x_bit_serial_poster.jpg" muted loop playsinline preload="metadata" aria-label="Bit-serial execution across planes"></video>
          <figcaption>A <em>b</em>-bit operation takes <em>b</em> cycles across all 3,600 PEs in lockstep—eliminating wasted energy on fixed wide datapaths.</figcaption>
        </figure>
        <figure class="cs-player is-hidden" data-concept="mac" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"Same SRAM, read sideways"},{"t":2.7,"label":"IMPORT: column → byte"},{"t":38.2,"label":"MAC: 4 lanes/cycle"},{"t":48.4,"label":"EXPORT to bit planes"},{"t":56.8,"label":"400 int8 MACs/cycle"}]'>
          <video data-auto src="assets/showcase/x_type2_patch.mp4" poster="assets/showcase/x_type2_patch_poster.jpg" muted loop playsinline preload="none" aria-label="Shared int8 MAC lanes inside each patch"></video>
          <figcaption>Transposed patch SRAM feeds 4 int8 MAC lanes per patch (400 chip-wide), delivering 5.6× neural speed-up at 5% die area.</figcaption>
        </figure>
        <figure class="cs-player is-hidden" data-concept="vpatch" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"60 × 60 (V = 1)"},{"t":13.5,"label":"120 × 120 (V = 4)"},{"t":22.7,"label":"240 × 240 (V = 16)"},{"t":31.9,"label":"V chosen in software"}]'>
          <video data-auto src="assets/showcase/x_virtual_patching.mp4" poster="assets/showcase/x_virtual_patching_poster.jpg" muted loop playsinline preload="none" aria-label="Virtual patching folds larger frames into PE memory"></video>
          <figcaption>Any frame larger than 60 × 60 folds into each PE's 1,024-bit scratchpad—letting one program switch scales (e.g., 10² → 60² → 120² in GBP-DFF).</figcaption>
        </figure>
        <figure class="cs-player is-hidden" data-concept="memory" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"60 × 60 image"},{"t":4.0,"label":"One patch: SRAM + core"},{"t":11.7,"label":"Bit-sliced rows"},{"t":16.9,"label":"8-bit image = 8 rows"},{"t":19.7,"label":"3,600 PEs in lock-step"}]'>
          <video data-auto src="assets/showcase/x_patch_structure.mp4" poster="assets/showcase/x_patch_structure_poster.jpg" muted loop playsinline preload="none" aria-label="In-pixel transposed patch SRAM"></video>
          <figcaption>Descriptors, previous frames, and recurrent hidden states stay in each patch's 1,024 × 36-bit local SRAM; only sparse points, flow fields, depth maps, or 1.6 KB latents leave the chip.</figcaption>
        </figure>
      </div>
    </div>
  </div>
</section>

<section class="cs-sec" id="platform">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <h2>Open Platform &amp; Deeper Documentation</h2>
      <p><strong>Work in progress.</strong> Full documentation, programming tutorials, and the ISA guide are currently being prepared and will be published here alongside the code release.</p>
    </div>

    <div class="cs-contact" style="margin-top:24px">
      <div>
        <h3>Contact</h3>
        <p>Questions about the architecture, FPGA prototype, simulator, or benchmarks:</p>
      </div>
      <div class="cs-btn-row" style="margin:0">
        <a class="cs-btn cs-btn--primary" href="mailto:maciej.lewandowski@postgrad.manchester.ac.uk">maciej.lewandowski@postgrad.manchester.ac.uk</a>
        <a class="cs-btn" href="https://github.com/mlewandowski0/near-memory-vision" target="_blank" rel="noopener">GitHub</a>
      </div>
    </div>
  </div>
</section>

<section class="cs-sec">
  <div class="cs-wrap">
    <div class="cs-refs-wrap">
      <h2>References</h2>
      {{ bibliography() }}
    </div>
  </div>
</section>
