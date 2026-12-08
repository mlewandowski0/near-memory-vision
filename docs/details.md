---
title: Technical Details
template: paper.html
---

<nav class="cs-subnav" aria-label="Technical details sections">
  <div class="cs-subnav__inner">
    <a class="cs-subnav__pill" href="index.html">← Visual Abstract</a>
    <a href="#ppa-primer">Interactive PPA Primer</a>
    <a href="#mini-simulator">Live 3×3 Simulator</a>
    <a href="#full-walkthrough">Full Architecture Walkthrough</a>
    <a href="#breakdown-accuracy">Cycles &amp; Accuracy</a>
    <a class="cs-subnav__pill" href="architecture/index.html">Full Docs →</a>
  </div>
</nav>

<section class="cs-sec cs-sec--hero cs-sec--compact">
  <div class="cs-wrap">
    <header class="cs-hero-header" style="margin-bottom:0;">
      <span class="cs-hero-eyebrow">Interactive Architecture &amp; Evaluation Details</span>
      <h1>Cereals Technical Details</h1>
      <p class="cs-hero-subtitle">Step through real instructions cycle by cycle, inspect all seven 60 × 60 architectural mechanisms, and review cycle breakdowns, integer accuracy, and evaluation methodology.</p>
      <div class="cs-btn-row">
        <a class="cs-btn cs-btn--primary" href="index.html">← Back to Visual Abstract</a>
        <a class="cs-btn" href="architecture/index.html">Architecture Docs</a>
        <a class="cs-btn" href="ISA.html">ISA Reference</a>
      </div>
    </header>
  </div>
</section>

<section class="cs-sec cs-sec--alt" id="ppa-primer">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <span class="cs-sec-eyebrow">Interactive Primer</span>
      <h2>How a pixel-processor array runs an edge filter</h2>
      <p>One controller broadcasts a single instruction to all processing elements at once. Click any pixel or instruction step to inspect the local hardware.</p>
    </div>

    <figure class="cs-card" id="fig-toy">
      <div class="cs-sim" id="cstoy">
        <div class="cs-toy-hw">
          <div>
            <h4>Hardware view: the array</h4>
            <canvas id="cstoy-chip" width="440" height="300" tabindex="0" aria-label="The chip: a controller and 18 by 18 processing elements; click one to select it"></canvas>
          </div>
          <div>
            <h4 id="cstoy-pe-title">Hardware view: selected processing element</h4>
            <canvas id="cstoy-pe" width="460" height="300" role="img" aria-label="Inside the selected processing element: photodiode, registers, ALU, flag and neighbour links"></canvas>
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
            <ol class="prog" id="cstoy-prog"></ol>
            <div class="readout" id="cstoy-read"></div>
          </div>
        </div>
      </div>
      <figcaption class="cs-figcap"><strong>Seven whole-array instructions.</strong> Every processor reads its pixel, shifts a copy from its west neighbour, computes the absolute difference, and sets a 1-bit predicate flag so only edge pixels write output.</figcaption>
    </figure>
  </div>
</section>

<section class="cs-sec" id="mini-simulator">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <span class="cs-sec-eyebrow">Cycle-Accurate Browser Simulator</span>
      <h2>Watch a real Cereals kernel execute, cycle by cycle</h2>
      <p>A live 3 × 3-patch (324-PE) Cereals array executing the same edge-detection kernel with our real ISA and bit-sliced patch SRAM in lockstep.</p>
    </div>

    <figure class="cs-card" id="fig-machine">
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
            <canvas id="cscm-chip" width="560" height="560" tabindex="0" aria-label="The chip: sequencer, instruction pipeline, 3 by 3 patches, buffers, and central reducer"></canvas>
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
      <figcaption class="cs-figcap"><strong>Tip:</strong> Click any instruction on the right to jump straight to it, switch displayed registers above the array, or drag the cycle slider. At the end of execution, every bit of all 324 PEs is checked against our Python reference simulator.</figcaption>
    </figure>
  </div>
</section>

<section class="cs-sec cs-sec--alt" id="full-walkthrough">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <span class="cs-sec-eyebrow">Complete 60 × 60 Mechanism Guide</span>
      <h2>All seven architectural mechanisms</h2>
      <p>Play or step frame-by-frame through every mechanism in the 60 × 60 Cereals design.</p>
    </div>

    <div class="cs-card" id="cs-explorer">
      <div class="cs-explorer">
        <div class="cs-explorer__nav" role="tablist" aria-label="Architecture concepts">
          <button type="button" class="cs-explorer__tab is-active" role="tab" aria-selected="true" data-concept="patch_structure">
            <span class="cs-explorer__tab-k">01 · Memory-first</span>
            <span class="cs-explorer__tab-t">Patches share one wide SRAM</span>
            <span class="cs-explorer__tab-d">36 PEs read one 36-bit bit-plane word in a single clock.</span>
          </button>
          <button type="button" class="cs-explorer__tab" role="tab" aria-selected="false" data-concept="equivalent_model">
            <span class="cs-explorer__tab-k">02 · Abstraction</span>
            <span class="cs-explorer__tab-t">One uniform PE-per-pixel view</span>
            <span class="cs-explorer__tab-d">Patches disappear in software; neighbour links cross borders.</span>
          </button>
          <button type="button" class="cs-explorer__tab" role="tab" aria-selected="false" data-concept="bit_serial">
            <span class="cs-explorer__tab-k">03 · Precision</span>
            <span class="cs-explorer__tab-t">Bit-serial variable precision</span>
            <span class="cs-explorer__tab-d">A b-bit operation takes b cycles—1 to 32 bits in software.</span>
          </button>
          <button type="button" class="cs-explorer__tab" role="tab" aria-selected="false" data-concept="predication">
            <span class="cs-explorer__tab-k">04 · Control</span>
            <span class="cs-explorer__tab-t">Per-PE predication</span>
            <span class="cs-explorer__tab-d">One bit masks writes locally and saves/restores in 1 cycle.</span>
          </button>
          <button type="button" class="cs-explorer__tab" role="tab" aria-selected="false" data-concept="type2_patch">
            <span class="cs-explorer__tab-k">05 · Dense math</span>
            <span class="cs-explorer__tab-t">Shared int8 MAC lanes</span>
            <span class="cs-explorer__tab-d">400 MAC lanes read the same scratchpad sideways for neural layers.</span>
          </button>
          <button type="button" class="cs-explorer__tab" role="tab" aria-selected="false" data-concept="news_reduce_broadcast">
            <span class="cs-explorer__tab-k">06 · Communication</span>
            <span class="cs-explorer__tab-t">Neighbours, reductions &amp; broadcast</span>
            <span class="cs-explorer__tab-d">Local NEWS shifts plus exact array-wide sums and broadcasts.</span>
          </button>
          <button type="button" class="cs-explorer__tab" role="tab" aria-selected="false" data-concept="virtual_patching">
            <span class="cs-explorer__tab-k">07 · Resolution</span>
            <span class="cs-explorer__tab-t">Virtual patching</span>
            <span class="cs-explorer__tab-d">Map 60², 120², 180², or 240² images onto the same hardware.</span>
          </button>
        </div>

        <div class="cs-explorer__stage">
          <figure class="cs-player" data-concept="patch_structure" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"60 × 60 image"},{"t":1.2,"label":"10 × 10 patches"},{"t":4.0,"label":"One patch: SRAM + core"},{"t":9.7,"label":"One pixel per PE"},{"t":11.7,"label":"Bit-sliced rows"},{"t":13.7,"label":"One read, 36 bits"},{"t":16.9,"label":"8-bit image = 8 rows"},{"t":19.7,"label":"3,600 PEs in lock-step"}]'>
            <video data-auto src="assets/showcase/x_patch_structure.mp4" poster="assets/showcase/x_patch_structure_poster.jpg" muted loop playsinline preload="none" aria-label="Patches share one wide memory"></video>
            <figcaption><strong>Patches share one wide memory.</strong> Each 6 × 6 patch owns one 1,024 × 36-bit SRAM macro where row <em>k</em> stores bit <em>k</em> of all 36 PEs.</figcaption>
          </figure>
          <figure class="cs-player is-hidden" data-concept="equivalent_model" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"Patch memory + core"},{"t":5.3,"label":"36 one-bit ALUs"},{"t":10.1,"label":"36 bit columns"},{"t":14.9,"label":"Column k = PE k"},{"t":20.5,"label":"Uniform 60 × 60 grid"},{"t":26.1,"label":"NEWS across borders"},{"t":30.5,"label":"Programmer view"}]'>
            <video src="assets/showcase/x_equivalent_model.mp4" poster="assets/showcase/x_equivalent_model_poster.jpg" muted loop playsinline preload="none" aria-label="The programmer sees one PE per pixel"></video>
            <figcaption><strong>Uniform 60 × 60 programmer view.</strong> Column <em>k</em> of a patch memory belongs exclusively to PE <em>k</em>, and neighbour links cross patch borders seamlessly.</figcaption>
          </figure>
          <figure class="cs-player is-hidden" data-concept="bit_serial" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"One PE memory"},{"t":1.5,"label":"MOV (8 cycles)"},{"t":11.8,"label":"MOVI clear (7 cycles)"},{"t":16.5,"label":"9-bit SUB (9 cycles)"},{"t":29.2,"label":"Sign extend (6 cycles)"},{"t":36.0,"label":"MOVP predicate (1 cycle)"},{"t":40.0,"label":"31 cycles across 3,600 PEs"}]'>
            <video src="assets/showcase/x_bit_serial.mp4" poster="assets/showcase/x_bit_serial_poster.jpg" muted loop playsinline preload="none" aria-label="Bit-serial arithmetic"></video>
            <figcaption><strong>Bit-serial arithmetic.</strong> Every instruction chooses its width (1–32 bits) and steps one bit plane per clock across all 3,600 PEs.</figcaption>
          </figure>
          <figure class="cs-player is-hidden" data-concept="predication" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"One pixel per PE"},{"t":4.8,"label":"Compare: SUBI 110"},{"t":11.2,"label":"MOVP p ← sign"},{"t":15.5,"label":"Masked write"},{"t":22.0,"label":"Save p: STP"},{"t":25.8,"label":"SETP all on"},{"t":29.2,"label":"Restore p"},{"t":33.0,"label":"One mask per virtual pixel"}]'>
            <video src="assets/showcase/x_predication.mp4" poster="assets/showcase/x_predication_poster.jpg" muted loop playsinline preload="none" aria-label="Per-PE predication"></video>
            <figcaption><strong>Per-PE predication.</strong> A 1-bit predicate flag gates writes locally and saves or restores to any bit plane in a single cycle.</figcaption>
          </figure>
          <figure class="cs-player is-hidden" data-concept="type2_patch" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"Same SRAM, read sideways"},{"t":2.7,"label":"IMPORT: column → byte"},{"t":19.1,"label":"4 columns → packed word"},{"t":23.5,"label":"9 words in 81 cycles"},{"t":38.2,"label":"MAC: 4 lanes/cycle"},{"t":46.0,"label":"SCALE back to int8"},{"t":48.4,"label":"EXPORT to bit planes"},{"t":56.8,"label":"400 int8 MACs/cycle"}]'>
            <video src="assets/showcase/x_type2_patch.mp4" poster="assets/showcase/x_type2_patch_poster.jpg" muted loop playsinline preload="none" aria-label="Shared int8 MAC lanes"></video>
            <figcaption><strong>Shared int8 MAC lanes.</strong> IMPORT transposes bit planes into packed int8 words in-patch; four MAC lanes accumulate in 24-bit registers, SCALE requantises, and EXPORT returns bit planes.</figcaption>
          </figure>
          <figure class="cs-player is-hidden" data-concept="news_reduce_broadcast" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"NEWS shift east"},{"t":10.2,"label":"Stream to central reducer"},{"t":19.2,"label":"Exact sum: 444"},{"t":23.1,"label":"Global broadcast"},{"t":42.9,"label":"Every PE receives 444"}]'>
            <video src="assets/showcase/x_news_reduce_broadcast.mp4" poster="assets/showcase/x_news_reduce_broadcast_poster.jpg" muted loop playsinline preload="none" aria-label="Neighbours, reductions and broadcast"></video>
            <figcaption><strong>Local shifts plus global statistics.</strong> NEWS shifts across patch borders at 1 cycle/bit; the central reducer computes exact SUM, AND, OR, and XOR over predicated PEs and broadcasts results globally.</figcaption>
          </figure>
          <figure class="cs-player is-hidden" data-concept="virtual_patching" data-step-offset="0.9" data-chapters='[{"t":0.0,"label":"60 × 60 (V = 1)"},{"t":3.0,"label":"One PE column"},{"t":13.5,"label":"120 × 120 (V = 4)"},{"t":22.7,"label":"240 × 240 (V = 16)"},{"t":31.9,"label":"V chosen in software"}]'>
            <video src="assets/showcase/x_virtual_patching.mp4" poster="assets/showcase/x_virtual_patching_poster.jpg" muted loop playsinline preload="none" aria-label="Virtual patching"></video>
            <figcaption><strong>Virtual patching.</strong> Software chooses <em>V</em> = 1, 4, 9, or 16 logical pixels per PE, letting one resident program operate across multiple resolutions.</figcaption>
          </figure>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="cs-sec" id="breakdown-accuracy">
  <div class="cs-wrap">
    <div class="cs-sec-head">
      <span class="cs-sec-eyebrow">Profile &amp; Numerical Verification</span>
      <h2>Cycle breakdown, integer accuracy &amp; methodology</h2>
    </div>

    <div class="cs-two-col">
      <div class="cs-card">
        <div class="cs-card__head">
          <div>
            <p class="cs-card__title">Array cycle breakdown (60 × 60 programs)</p>
            <p class="cs-card__sub">RTL-exact cycle model across instruction classes.</p>
          </div>
        </div>
        <div class="cs-chart-key" id="cs-breakdown-key"></div>
        <svg id="cs-breakdown-svg" class="cs-svg-chart" viewBox="0 0 680 232" role="img" aria-label="Stacked horizontal bars of array cycles by instruction category"></svg>
        <p class="cs-figcap">Classical and recurrent workloads spend most cycles in bit-serial arithmetic and local movement. In contrast, <strong>fViT-6</strong> spends 30% on the MAC lanes, 37% streaming weights/KV from the on-chip store, and 22% converting layouts.</p>
      </div>

      <div class="cs-card">
        <div class="cs-card__head">
          <div>
            <p class="cs-card__title">Exact integer accuracy vs. float32</p>
            <p class="cs-card__sub">Every timed board output matches its integer reference bit for bit.</p>
          </div>
        </div>
        <ul class="cs-acc-list">
          <li><strong>PyrLK optical flow</strong>4.0% higher median endpoint error vs. floating-point reference.</li>
          <li><strong>GBP-DFF dense depth</strong>4.8% higher mean absolute error across 654 evaluated NYU Depth v2 scenes.</li>
          <li><strong>fViT-6 segmentation</strong>Mean IoU decreases by 0.015 on COCO (0.569 vs. 0.584) and 0.020 on SA-1B (0.654 vs. 0.674).</li>
          <li><strong>MobileNet v1 (ImageNet)</strong>65.23% top-1 accuracy in exact integer arithmetic vs. 67.97% in float32 (160 × 160).</li>
          <li><strong>Small MNIST CNNs</strong>98.35% (ternary SCAMP-5 architecture) and 98.73% (LeNet-5-like RETINE architecture).</li>
        </ul>
      </div>
    </div>

    <div class="cs-card" style="margin-top: 24px;">
      <div class="cs-card__head">
        <div>
          <p class="cs-card__title">Measurement &amp; 45 nm modelling boundaries</p>
          <p class="cs-card__sub">Keeping hardware measurements and post-layout projections cleanly separated.</p>
        </div>
      </div>
      <div class="cs-prose-block" style="max-width:none !important;">
        <p><strong>FPGA prototype:</strong> AMD Kria KV260 running a 60 × 60 PE array at 200 MHz (400 MHz double-pumped block RAMs, 400 DSP slices, 86% LUTs) alongside four 1.333 GHz Arm Cortex-A53 cores. Every timed interval is unbatched and runs end-to-end from input in DRAM to verified output in host memory. Energy above idle subtracts empty-PL idle power (~1.1 W of loaded FPGA static power is charged to Cereals).</p>
        <p><strong>45 nm silicon model:</strong> Placed and detail-routed with Yosys + OpenROAD on FreePDK45 / NanGate45 (17.98 mm², 0 DRC) with CACTI 7 SRAM abstracts, signed off on extracted parasitics at 375 MHz (typical corner). The 45 nm system model combines routed chip energy, a datasheet image-sensor energy term (2.0 nJ/pixel), and a scaled Arm host term, excluding external DRAM and board regulators.</p>
      </div>
    </div>
  </div>
</section>
