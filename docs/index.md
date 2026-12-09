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
      <h1>An Open, Digital Pixel-Processor Array for Near-Memory Computer Vision</h1>
      <p class="cs-authors">
        <a href="mailto:maciej.lewandowski@postgrad.manchester.ac.uk">Maciej Lewandowski</a>,
        Nicholas Fry, Shinjeong Kim, Andrew J. Davison, Paul H. J. Kelly and Piotr Dudek
      </p>
      <p class="cs-affil">University of Manchester · Imperial College London</p>
      <figure class="cs-hero-array">
        <canvas id="cs-hero-array" width="1320" height="720" data-assets="assets/hero/" role="img" aria-label="A guided tour of the array. It starts as 60 by 60 processing elements showing the name Cereals. One element is drawn as a block diagram: 1,024 bits of memory, a 1-bit ALU, links to its four neighbours and shared multipliers. A program can split that memory between 4, 9 or 16 image locations per element, giving 120, 180 and 240 pixels a side. One location of 64 bits copies its east neighbour and subtracts it bit by bit, and the array shows the edges of the name. The tour ends with two applications: feature tracking at 4,050 frames per second, and optical flow at 1,900 fields per second, shown as colours and arrows on three moving objects."></canvas>
        <figcaption>
          <div class="cs-hero-ctl">
            <button type="button" id="cs-hero-play" aria-label="Pause the animation">❚❚</button>
            <div id="cs-hero-timeline" role="group" aria-label="Chapters of the animation; click or drag to move"></div>
          </div>
          <span id="cs-hero-note">60 × 60 processing elements.</span>
          <span id="cs-hero-mem"></span>
        </figcaption>
      </figure>
      <p class="cs-hero-subtitle">
        <strong>Cereals</strong> is an open, digital pixel-processor array with the SCAMP programming model [@dudek2005scamp; @SCAMP]: 1,024 bits of memory per processing element, multi-resolution processing up to 240 × 240, and shared int8 multipliers for neural workloads, running on a 249 USD FPGA board.
      </p>
      <div class="cs-btn-row">
        <a class="cs-btn cs-btn--primary" href="#workloads">What it runs</a>
        <a class="cs-btn" href="#program">Simulator</a>
        <a class="cs-btn" href="#how-it-works">How it works</a>
        <a class="cs-btn" href="#results">Results</a>
        <a class="cs-btn" href="details.html">Technical details</a>
        <a class="cs-btn" href="https://github.com/mlewandowski0/near-memory-vision" target="_blank" rel="noopener">Code</a>
      </div>
      <p class="cs-hero-note">
        In the repository: the simulator, the host runtime and the workload programs. The FPGA bitstream for the KV260 is <a href="https://github.com/mlewandowski0/near-memory-vision/releases">released</a>, with <a href="https://github.com/mlewandowski0/near-memory-vision/tree/main/hardware/fpga/kv260">five steps to run it</a>; the RTL will follow. To use the RTL before then, contact the
        <a href="mailto:maciej.lewandowski@postgrad.manchester.ac.uk?subject=Cereals%20RTL">authors</a>.
      </p>
    </header>
  </div>
</section>

<section class="cs-sec" id="workloads">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>What it runs</h2>
      <p>
        Cereals is programmed like SCAMP [@dudek2005scamp; @SCAMP; @bose_live_2023]: one instruction stream, executed by every pixel at once. The repository holds the complete program for each workload below, with an independent reference it is checked against. The numbers on the tabs are measured on the KV260 FPGA board and compared with a Jetson Nano in its 10 W mode.
      </p>
    </div>

    <div class="cs-ws" id="cs-ws">
      <div class="cs-ws__tabs" role="tablist" aria-label="Vision workloads running on Cereals">
        <button class="cs-ws__btn is-active" type="button" role="tab" aria-selected="true" data-wl="dip">
          <span class="cs-ws__btn-name">Feature tracking</span>
          <span class="cs-ws__btn-sub">4,050 fps</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="pyrlk">
          <span class="cs-ws__btn-name">Optical flow</span>
          <span class="cs-ws__btn-sub">1,900 fields/s</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="gbp">
          <span class="cs-ws__btn-name">Depth from focus</span>
          <span class="cs-ws__btn-sub">658 maps/s</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="fvit">
          <span class="cs-ws__btn-name">Vision transformer</span>
          <span class="cs-ws__btn-sub">574 crops/s</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="pixelrnn">
          <span class="cs-ws__btn-name">Recurrent video encoder</span>
          <span class="cs-ws__btn-sub">3,218 clips/s</span>
        </button>
        <button class="cs-ws__btn" type="button" role="tab" aria-selected="false" data-wl="cnns">
          <span class="cs-ws__btn-name">CNNs</span>
          <span class="cs-ws__btn-sub">66.6 µs per digit</span>
        </button>
      </div>

      <div class="cs-ws__stage">

        <!-- 1. DIP -->
        <div class="cs-ws__pane" data-wl="dip">
          <div class="cs-ws__meta">
            <h3>Feature tracking</h3>
            <p>Descriptor-in-Pixel [@Bose_2025_CVPR] at 240 × 240. Each pixel keeps an 8-bit descriptor and follows it with bit-serial logic and neighbour moves; only feature coordinates leave the array. It is 1.3× faster than the published SCAMP-7 implementation. <a href="workloads/dip.html">Notes →</a></p>
            <dl class="cs-nums">
              <div><dt>4,050</dt><dd>frames per second</dd></div>
              <div><dt>1.4×</dt><dd>faster than Jetson Nano</dd></div>
              <div><dt>1.8×</dt><dd>less energy per frame than Jetson Nano</dd></div>
            </dl>
          </div>
          <div class="cs-ws__media">
          <figure class="cs-player" id="fig-dip">
            <video data-auto src="assets/showcase/dip_tracking.mp4" poster="assets/showcase/dip_tracking_poster.jpg" muted loop playsinline preload="metadata" aria-label="Descriptor-in-Pixel feature tracking"></video>
            <figcaption>The reference tracker on a simulated flight over an aerial photograph. It follows about 300 features; 16 are drawn, each with its whole path. Photograph: <a href="https://commons.wikimedia.org/wiki/File:Orthophoto_may_2023.jpg">Wikimedia Commons</a>, CC0.</figcaption>
          </figure>
          </div>
        </div>

        <!-- 2. PyrLK -->
        <div class="cs-ws__pane is-hidden" data-wl="pyrlk">
          <div class="cs-ws__meta">
            <h3>Optical flow</h3>
            <p>Three-level pyramidal Lucas–Kanade [@bouguet2001pyramidal] on 180 × 180 frames. Every element solves its own 2 × 2 system and keeps the previous frame in its memory. <a href="workloads/pyrlk.html">Notes →</a></p>
            <dl class="cs-nums">
              <div><dt>1,900</dt><dd>flow fields per second</dd></div>
              <div><dt>1.7×</dt><dd>faster than Jetson Nano</dd></div>
              <div><dt>2.1×</dt><dd>less energy per field than Jetson Nano</dd></div>
            </dl>
          </div>
          <div class="cs-ws__media">
          <figure class="cs-player" id="fig-pyrlk">
            <video data-auto src="assets/showcase/pyrlk_flow.mp4" poster="assets/showcase/pyrlk_flow_poster.jpg" muted loop playsinline preload="none" aria-label="Pyramidal Lucas-Kanade optical flow"></video>
            <figcaption>A fixed camera above a roundabout. Left: the 180 × 180 input. Right: the 60 × 60 flow field of the reference model, averaged over three frames; colour is direction, white is no motion. Video: <a href="https://commons.wikimedia.org/wiki/File:Roundabout_14_61.webm">Wikimedia Commons</a>, CC0.</figcaption>
          </figure>
          </div>
        </div>

        <!-- 3. GBP-DFF -->
        <div class="cs-ws__pane is-hidden" data-wl="gbp">
          <div class="cs-ws__meta">
            <h3>Depth from focus</h3>
            <p>A depth map from a 32-frame focal sweep [@martel_DFF; @lewandowski_inpainting_2026], filled in by Gaussian belief propagation [@Ortiz2021visualGBP] at three resolutions within one program. <a href="workloads/gbp-dff.html">Notes →</a></p>
            <dl class="cs-nums">
              <div><dt>658</dt><dd>depth maps per second</dd></div>
              <div><dt>0.9×</dt><dd>the speed of Jetson Nano</dd></div>
              <div><dt>1.4×</dt><dd>less energy per map than Jetson Nano</dd></div>
            </dl>
          </div>
          <div class="cs-ws__media">
          <figure class="cs-player" id="fig-gbp" data-chapters='[{"t":0.0,"label":"1. RGB focal sweep"},{"t":4.0,"label":"2. Scale 1: 10 × 10"},{"t":7.2,"label":"3. Scale 2: 60 × 60"},{"t":11.2,"label":"4. Scale 3: 120 × 120"},{"t":14.2,"label":"Final depth"}]'>
            <video data-auto src="assets/showcase/gbp_dff.mp4" poster="assets/showcase/gbp_dff_poster.jpg" muted loop playsinline preload="none" aria-label="Depth from focus with multi-resolution Gaussian belief propagation"></video>
          </figure>
          </div>
        </div>

        <!-- 4. fViT -->
        <div class="cs-ws__pane is-hidden" data-wl="fvit">
          <div class="cs-ws__meta">
            <h3>Vision transformer</h3>
            <p>The encoder of a foveated vision transformer, after Segment This Thing [@schmidt2025segment]: 100 tokens, one per patch of the array, with the matrix products on the shared int8 multipliers. To our knowledge the first transformer on a pixel-processor array. <a href="workloads/fvit.html">Notes →</a></p>
            <dl class="cs-nums">
              <div><dt>574</dt><dd>crops per second</dd></div>
              <div><dt>1.0×</dt><dd>the speed of Jetson Nano</dd></div>
              <div><dt>1.8×</dt><dd>less energy per crop than Jetson Nano</dd></div>
            </dl>
          </div>
          <div class="cs-ws__media">
          <figure class="cs-still">
            <img src="assets/showcase/fvit_masks.jpg" alt="Five photographs in three rows: the photograph divided into 100 boxes, small at the centre and large at the edge; the same photograph after tokenisation, sharp at the centre and coarse at the edge; and the predicted mask of the object at its centre" loading="lazy">
            <figcaption>Five photographs the model was not trained on. Top: the crop and its 100 foveated tokens, small at the centre and large at the edge. Middle: what the array receives, every token reduced to 6 × 6 values. Bottom: the mask predicted from the encoder's output. The encoder is the one measured on the board, modelled bit for bit; the decoder is ours, a small network that runs on the host, trained on 18,000 COCO crops. Over 244 held-out objects the mean overlap with the true mask (IoU) is 0.71; the five shown lie between 0.67 and 0.88. Photographs: COCO val2017, CC BY 2.0 (<a href="assets/showcase/fvit_masks.json">sources</a>).</figcaption>
          </figure>
          </div>
        </div>

        <!-- 5. PixelRNN -->
        <div class="cs-ws__pane is-hidden" data-wl="pixelrnn">
          <div class="cs-ws__meta">
            <h3>Recurrent video encoder</h3>
            <p>PixelRNN [@So_2024_CVPR] turns 16 frames into a 3.5 KB latent inside the array, so only the latent crosses the link to the host. It is 34× faster than the same network on the Sony IMX500. <a href="workloads/pixelrnn.html">Notes →</a></p>
            <dl class="cs-nums">
              <div><dt>3,218</dt><dd>clips per second</dd></div>
              <div><dt>1.7×</dt><dd>faster than Jetson Nano</dd></div>
              <div><dt>2.4×</dt><dd>less energy per clip than Jetson Nano</dd></div>
            </dl>
          </div>
          <div class="cs-ws__media">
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
              <span><i style="background:#C8641B"></i>Jetson Nano encoder</span>
              <span><i style="background:#9CA3AF"></i>Host decoder (same in both)</span>
            </div>
            <div class="cs-pipe-bars" id="cs-pipe-bars"></div>
          </div>
          </div>
        </div>

        <div class="cs-ws__pane is-hidden" data-wl="cnns">
          <div class="cs-ws__meta">
            <h3>Convolutional networks</h3>
            <p>Three CNNs run on the same array, each beside a published in-sensor result. On MobileNet the IMX500, a fixed CNN processor, is faster than Cereals.</p>
            <dl class="cs-nums">
              <div><dt>66.6 µs</dt><dd>ternary MNIST CNN</dd></div>
              <div><dt>4.1×</dt><dd>faster than SCAMP-5</dd></div>
              <div><dt>58×</dt><dd>faster than RETINE</dd></div>
            </dl>
          </div>
          <div class="cs-ws__media">
            <div class="cs-tablewrap">
        <table class="cs-table">
          <thead>
            <tr><th>Network</th><th>Task</th><th class="r">Cereals, FPGA</th><th class="r">Cereals, 45 nm*</th><th class="r">Published in-sensor result</th></tr>
          </thead>
          <tbody>
            <tr><td><strong>Ternary CNN</strong> [@bose2020fully]</td><td>MNIST digits, 32 × 32, 98.35%</td><td class="r">66.6 µs</td><td class="r">33.7 µs<br>27.2 µJ</td><td class="r">SCAMP-5: 272 µs, 272 µJ</td></tr>
            <tr><td><strong>LeNet-5-like CNN</strong> [@millet20195500]</td><td>MNIST digits, 24 × 24, 98.73%</td><td class="r">64.7 µs</td><td class="r">32.8 µs<br>25.3 µJ</td><td class="r">RETINE: 3.77 ms</td></tr>
            <tr><td><strong>MobileNet v1</strong></td><td>ImageNet, 160 × 160, 65.23% top-1 in int8 (67.97% in float)</td><td class="r">14.8 ms<br>39.5 mJ</td><td class="r">9.97 ms<br>5.6 mJ</td><td class="r">IMX500 [@eki2021cnn]: 4.80 ms<br>(at 224 × 224)</td></tr>
          </tbody>
        </table>
      </div>
      <p class="cs-figcap">*Post-layout estimate at 375 MHz. </p>
          </div>
        </div>
      </div>
    </div>

  </div>
</section>

<section class="cs-sec" id="program">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>Simulation framework</h2>
      <p>
        Programs are written in Python and run in a simulator that counts their cycles; the same program is exported to the board. A register is a named range of each pixel's 1,024 bits, and every operation runs in all pixels at once.
      </p>
    </div>

    <div class="cs-program">
      <div>
        <pre class="cs-code" id="cs-pycode"><code>b = KernelBuilder("edge_count")
I = b.reg("I",  0,  8)          <span class="c"># the pixel</span>
P = b.reg("P",  8, 18)          <span class="c"># its west neighbour</span>
T = b.reg("T", 18, 28)          <span class="c"># their difference, signed</span>
E = b.reg("E", 28, 36)          <span class="c"># the edge image</span>
M = b.reg("M", 36, 37)          <span class="c"># the edge mask</span>

<span class="cs-line" data-pc="0">b.setp()                        <span class="c"># every pixel takes part</span></span><span class="cs-line" data-pc="1">b.load_u8(I)                    <span class="c"># the frame arrives</span></span><span class="cs-line" data-pc="2">b.news(P.view(0, 8), I, EAST)   <span class="c"># copy the west neighbour</span></span><span class="cs-line" data-pc="3">b.mov(T.view(0, 8), I)</span><span class="cs-line" data-pc="4">b.sub(T, P)                     <span class="c"># T = I - west</span></span><span class="cs-line" data-pc="5">b.abs(T, T)</span><span class="cs-line" data-pc="6">b.subi(T, 24)                   <span class="c"># negative where |T| &lt; 24</span></span><span class="cs-line" data-pc="7">b.predicate_from(T, bit=9)      <span class="c"># sign bit: the non-edges</span></span><span class="cs-line" data-pc="8">b.invp()                        <span class="c"># invert: now the edges</span></span><span class="cs-line" data-pc="9">b.movi(E, 255)                  <span class="c"># write 255 there</span></span><span class="cs-line" data-pc="10">b.store_predicate(M)</span><span class="cs-line" data-pc="11">b.reduce(SUM, M)                <span class="c"># count the edges</span></span><span class="cs-line" data-pc="12">b.setp().store_u8(E)            <span class="c"># the edge image leaves</span></span></code></pre>
      </div>
      <div class="cs-program__side">
        <h3>An edge detector in 13 lines</h3>
        <p>Mark the pixels that differ from their west neighbour by at least 24, and count them. The five registers are the program's whole memory map: 37 of 1,024 bits.</p>
        <p>The simulation below runs these 13 lines one at a time. The line being executed is highlighted here, and clicking a line jumps to it.</p>
        <p><a class="cs-btn" href="#cs-sim-tabs">See the simulation ↓</a></p>
        <p class="cs-figcap"><code>simulation/examples/edge_count.py</code>; a test checks it against NumPy at 60 × 60.</p>
      </div>
    </div>

    <div class="cs-card" style="margin-bottom:24px" id="cs-sim-tabs">
      <div class="cs-card__head">
        <div>
          <h3 class="cs-card__title">Simulation of the program above</h3>
          <p class="cs-card__sub">Each line is one instruction, sent to every pixel. The second view runs the same program on a SCAMP-style analogue array [@dudek2005scamp; @SCAMP; @bose_live_2023].</p>
        </div>
        <div class="cs-seg" id="cs-sim-mode" role="group" aria-label="Interactive simulator view">
          <button type="button" class="is-active" data-sim="cscm">Cereals</button>
          <button type="button" data-sim="cstoy">SCAMP</button>
        </div>
      </div>

      <div class="cs-sim-pane" data-sim="cscm">
        <div class="cs-sim" id="cscm" tabindex="-1">
          <div class="cs-narr" aria-live="polite">
            <div class="cs-narr__step" id="cscm-step"></div>
            <div class="cs-narr__say" id="cscm-status"></div>
            <div class="cs-narr__meta" id="cscm-meta"></div>
          </div>
          <div class="controls cs-ctl">
            <button type="button" class="primary" id="cscm-run">▶ Autopilot</button>
            <button type="button" id="cscm-backi" title="Back one line of the program">← Previous line</button>
            <button type="button" id="cscm-instr" title="Run the next line of the program">Next line →</button>
            <button type="button" id="cscm-reset">Restart</button>
            <input type="range" id="cscm-time" min="0" max="1" value="0" aria-label="Position in the program, in clock cycles">
          </div>
          <details class="cs-ctl-more">
            <summary>Finer control</summary>
            <div class="controls">
              <button type="button" id="cscm-back" title="Back one clock cycle (,)">← one cycle</button>
              <button type="button" id="cscm-cycle" title="Forward one clock cycle (.)">one cycle →</button>
              <label for="cscm-speed">Autopilot speed</label>
              <select id="cscm-speed"><option value="60">slow</option><option value="30" selected>normal</option><option value="10">fast</option></select>
            </div>
          </details>
          <div class="cs-cm-top">
            <div>
              <h4><span class="cs-n">1</span> The program <small>clock cycles per line on the right</small></h4>
              <ol class="prog" id="cscm-prog"></ol>
              <div class="check" id="cscm-check"></div>
            </div>
            <div>
              <h4><span class="cs-n">2</span> The array <small>click a pixel to inspect it</small></h4>
              <div class="views" id="cscm-views" role="group" aria-label="Displayed register"></div>
              <canvas id="cscm-chip" width="560" height="560" tabindex="0" aria-label="The chip: sequencer, SIMD broadcast, 3 by 3 patches, buffers, and central reducer"></canvas>
            </div>
            <div>
              <h4><span class="cs-n">3</span> <span id="cscm-mem-title">Memory of the selected patch</span></h4>
              <canvas id="cscm-mem" width="460" height="450" aria-label="Patch memory: one row per SRAM bit-plane address (0 to 36), one column per PE"></canvas>
              <div class="legend">
                <span><i style="background:#F6C9A5"></i>word written</span>
                <span><i style="background:#C8DBF0"></i>words read</span>
                <span><i style="background:#111111"></i>bit = 1</span>
                <span><i style="border:2px solid #C8641B"></i>selected PE</span>
              </div>
              <div class="pe" id="cscm-pe"></div>
            </div>
          </div>
        </div>
        <p class="cs-figcap">A 3 × 3-patch corner of the array running the program above: 221 cycles with the frame transfers, 1.11 µs at 200 MHz. The last line's <code>setp()</code> (one cycle) is not animated.</p>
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
        <p class="cs-figcap">The same program on a SCAMP-style analogue array: 11 clock cycles in 7 steps, 1.10 µs at the 10 MHz of SCAMP-5 and SCAMP-7.</p>


      </div>
    </div>
  </div>
</section>

<section class="cs-sec" id="compare">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>Compared with SCAMP-5</h2>
      <p>
        SCAMP-5 [@dudek2005scamp; @SCAMP] is the pixel-processor array most vision work has been done on, and Cereals keeps its programming model. The two differ in what each pixel holds and how it computes.
      </p>
    </div>
    <div class="cs-tablewrap">
      <table class="cs-table cs-table--compare">
        <thead>
          <tr><th></th><th>SCAMP-5</th><th>Cereals</th></tr>
        </thead>
        <tbody>
          <tr><th>Processing elements</th><td>256 × 256</td><td>60 × 60</td></tr>
          <tr><th>Image size</th><td>256 × 256, fixed</td><td>60, 120, 180 or 240 a side, chosen in the program</td></tr>
          <tr><th>State per element</th><td>6 analogue values and 13 bits</td><td>1,024 bits, divided into registers by the program</td></tr>
          <tr><th>Arithmetic</th><td>Analogue: add, negate, halve; about 8-bit accuracy</td><td>Exact integers, bit-serial, any width</td></tr>
          <tr><th>Multiplication</th><td>Composed from additions and halvings</td><td>4 int8 multiply-accumulate lanes shared by every 36 elements</td></tr>
          <tr><th>Clock</th><td>10 MHz</td><td>200 MHz on the FPGA; 375 MHz estimated in 45 nm</td></tr>
          <tr><th>Image sensor</th><td>A photodiode in every element</td><td>None yet: frames come from the host</td></tr>
          <tr><th>Form</th><td>180 nm chip</td><td>FPGA board (249 USD); 45 nm layout, not fabricated</td></tr>
        </tbody>
      </table>
    </div>
    <p class="cs-figcap">SCAMP-5 values as reported in its publications. One analogue operation acts on a whole value in one cycle; a bit-serial operation takes one cycle per bit.</p>
  </div>
</section>

<section class="cs-sec" id="how-it-works">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>How it works</h2>
      <p>
        Analogue pixel-processor arrays keep state beside the pixel, but only a few values per pixel, at about 8-bit accuracy and without multipliers. Cereals is the digital counterpart: more memory per pixel, exact arithmetic at a width the program chooses, and shared multipliers.
      </p>
    </div>

    <div class="cs-explorer" id="cs-explorer">
      <div class="cs-explorer__nav" role="tablist" aria-label="Core architectural ideas">
        <button class="cs-explorer__tab is-active" type="button" role="tab" aria-selected="true" data-concept="bitserial">
          <span class="cs-explorer__tab-t">Bit-serial precision</span>
          <span class="cs-explorer__tab-d">Pay cycles strictly in proportion to operand width—from 1-bit masks to 26-bit sums.</span>
        </button>
        <button class="cs-explorer__tab" type="button" role="tab" aria-selected="false" data-concept="mac">
          <span class="cs-explorer__tab-t">Shared int8 MAC lanes</span>
          <span class="cs-explorer__tab-d">Four MAC lanes per patch read transposed bit planes directly for CNNs and transformers.</span>
        </button>
        <button class="cs-explorer__tab" type="button" role="tab" aria-selected="false" data-concept="vpatch">
          <span class="cs-explorer__tab-t">Virtual patching</span>
          <span class="cs-explorer__tab-d">Fold 120 × 120, 180 × 180, or 240 × 240 frames into PE memory in software.</span>
        </button>
        <button class="cs-explorer__tab" type="button" role="tab" aria-selected="false" data-concept="memory">
          <span class="cs-explorer__tab-t">In-pixel memory</span>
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

<section class="cs-sec" id="limits">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>Limits</h2>
    </div>
    <ul class="cs-limits">
      <li><strong>No image sensor.</strong> The prototype is an FPGA; frames are supplied by the board's processor. The rates on this page describe the processing, not a complete camera.</li>
      <li><strong>The 45 nm chip is a layout, not silicon.</strong> Its numbers are post-layout estimates (17.98 mm², 375 MHz). Its design files are not part of this release.</li>
      <li><strong>One board.</strong> The FPGA results were measured on a single KV260; the design has not been characterised across boards, voltage or temperature.</li>
      <li><strong>60 × 60 elements.</strong> Larger images share each element's memory: 240 × 240 leaves 64 bits per location, each operation takes more cycles, and the program must handle the borders between locations itself.</li>
      <li><strong>Bit-serial cost.</strong> Time grows with word width. Large convolutional networks are slower than on a dedicated CNN processor (MobileNet v1: 14.8 ms, against 4.8 ms on the IMX500).</li>
      <li><strong>Older baselines.</strong> SCAMP-5, SCAMP-7 and RETINE are 180 nm and 130 nm chips with sensors; part of any speed gap is process technology.</li>
    </ul>
  </div>
</section>

<section class="cs-sec" id="results">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>Results</h2>
      <p>
        Six workloads, measured on the KV260 and estimated for the 45 nm layout, against an Arm A53, two NVIDIA Jetson boards and the published in-sensor chips. The 45 nm design files are not part of this release.
      </p>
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
          <span><i style="background:#C8641B"></i>Cereals FPGA (KV260, 200 MHz measured)</span>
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
          <span><i style="background:#C8641B"></i>Cereals (FPGA, 200 MHz)</span>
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

<section class="cs-sec" id="platform">
  <div class="cs-wrap">
    <div class="cs-sec-head cs-sec-head--center">
      <h2>Code, documentation and contact</h2>
    </div>

    <div class="cs-release">
      <div>
        <h3>In the repository now</h3>
        <ul>
          <li>Python simulator and <code>KernelBuilder</code>, with examples</li>
          <li>Host runtime, driver and host simulator (C++)</li>
          <li>Workload programs, their references and the CPU baselines</li>
          <li>The sources of this site</li>
          <li>The KV260 bitstream, on the <a href="https://github.com/mlewandowski0/near-memory-vision/releases">Releases page</a>, with <a href="https://github.com/mlewandowski0/near-memory-vision/tree/main/hardware/fpga/kv260">five steps to run it</a></li>
        </ul>
      </div>
      <div>
        <h3>Coming</h3>
        <ul>
          <li>The RTL. Interested before its release? <a href="mailto:maciej.lewandowski@postgrad.manchester.ac.uk?subject=Cereals%20RTL">Contact the authors</a>.</li>
          <li>Model weights and input sequences</li>
          <li>The paper</li>
        </ul>
      </div>
      <div>
        <h3>Documentation</h3>
        <p>The <a href="details.html">technical details</a> and the pages behind them are a draft: they have not yet been reviewed, and parts describe the RTL, which is not released yet.</p>
        <p>Licence: <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noopener">CC BY-NC-SA 4.0</a>. <a href="project/cite.html">How to cite</a>.</p>
      </div>
    </div>

    <div class="cs-contact" style="margin-top:24px">
      <div>
        <h3>Contact</h3>
        <p>Questions about the architecture, the simulator or the benchmarks:</p>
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
