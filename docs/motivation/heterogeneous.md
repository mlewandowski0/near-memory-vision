# Vision workloads are heterogeneous

Large learned models now generalise across many vision problems, but edge systems still need classical methods for robustness, accuracy and energy, and often mix the two in one pipeline. In-sensor hardware has so far served one side or the other; Cereals is designed to serve both from one fabric and one memory.
{: .lead }

## Large models changed computer vision

For decades, computer vision has been organised around three broad problems, *reconstruction*,
*registration* and *recognition*, known as the three Rs [@cipolla2007recent; @farinella2013advanced].
The ability of large learned models to generalise across domains was first demonstrated in natural
language processing [@brown2020language; @wei2022finetuned; @sanh2022multitask], and has since
carried over to vision. Learned models with a few hundred million or more parameters now generalise
across domains first in recognition [@zhai2022scaling; @dehghani2023scaling; @chen2023pali; @chen2024internvl],
then in registration [@edstedt2024roma; @dong2025reloc3r] and reconstruction
[@leroy2024grounding; @wang2025vggt; @lin2026depth; @yang2024depth; @ke2025marigold].

## But edge systems remain heterogeneous

In the edge applications Cereals targets, several problems remain that large learned models
alone cannot easily solve:

- they remain vulnerable to **out-of-distribution data**
  [@zheng2024marineinst; @lian2024diving; @zhang2024fantastic; @radford2021learning; @mazurowski2023segment];
- they can **fall short in accuracy** [@wang2025vggt; @duisterhof2025mast3rsfm; @elflein2025light3r; @li2025megasam];
- a significant part, or all, of a problem can be solved by a **classical pipeline with far less
  energy** [@Bose_2017_ICCV; @riku_bitvo; @Bose_2019_ICCV_camcnn; @bose2020fully; @Bose_2025_CVPR].

As a result, systems still switch between large models and classical methods as needed
[@mccormac2017semanticfusion; @runz2018maskfusion; @kassab2024lexis; @yamazaki2024openfusion; @tian2025drivevlm; @berrielmartins2025openvocabulary],
or combine both within a single pipeline
[@murai2025mast3r; @maggio2025vggtslam; @jatavallabhula2023conceptfusion; @gu2024conceptgraphs; @keetha2024anyloc; @duisterhof2025mast3rsfm].

## Two workload classes, one fabric

Classical and learned pipelines differ fundamentally in their workload characteristics
[@gan2021eudoxus; @liu2021archytas; @hao2024orianna; @suleiman2019navion; @jouppi2017indatacenter; @chen2016eyeriss].
Classical pipelines are irregular, local and often low-precision: comparisons, shifts, small sums,
iterative solvers. Learned pipelines are dominated by dense 8-bit multiply–accumulates over many
parameters.

Existing in- and near-sensor computing has concentrated on one of the two
[@du2015shidiannao; @likamwa2016redeye; @eki2021cnn; @ma2023leca; @SCAMP; @millet20195500; @schmitz2017vision; @yamazaki2017vision],
or handled workloads from before the era of large models [@yang2018heterogeneous]. Running a modern
vision pipeline therefore still depends heavily on off-sensor processors.

Cereals instead puts both workload classes on one compute fabric with one local memory:

| Need | Cereals mechanism | Workload that uses it |
|---|---|---|
| local, low-precision, per-pixel work | bit-serial PEs, NEWS, predication | [Descriptor-in-Pixel](../workloads/dip.md), [optical flow](../workloads/pyrlk.md) |
| state kept between frames or iterations | 1,024 bits of memory per PE | [PixelRNN](../workloads/pixelrnn.md), [GBP depth](../workloads/gbp-dff.md) |
| several resolutions in one program | virtual patching | [GBP depth](../workloads/gbp-dff.md), [optical flow](../workloads/pyrlk.md) |
| frame-wide statistics and exchange | reductions and broadcasts | [GBP depth](../workloads/gbp-dff.md), [fViT](../workloads/fvit.md) |
| dense int8 matrix products | shared MAC lanes in every patch | [fViT](../workloads/fvit.md) |
| floating-point decoders, classifiers, irregular control | the CPU on the same chip | [fViT](../workloads/fvit.md), [PixelRNN](../workloads/pixelrnn.md) |

Next: [where Cereals sits](related-work.md) among other designs.
