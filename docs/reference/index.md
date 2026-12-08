# Reference

The exact, checked description of the deployed design: parameters, instruction encodings, cycle costs and hazards. The pages in this section are tested against the RTL and the simulators, so they are the place to look when you need a precise answer.
{: .lead }

| Page | Contents |
|---|---|
| [Architecture](../architecture.md) | geometry, patch storage, Type-2 widths, communication, I/O and the AXI register map |
| [ISA](../ISA.md) | the 32-bit instruction word, every family and operation, cycle costs, hazards and worked encodings |
| [Controller](../instruction_decoding_and_controller.md) | decode, instruction distribution, kernel completion and frame ownership |
| [Type-2 compute](../type2_compute.md) | the packed MAC path, worked by hand |
| [Type-2 in depth](../type2_in_depth.md) | the same path through the RTL source |
| [Systolic walkthrough](../systolic_walkthrough.md) and [systolic mode reference](../systolic_array_mode.md) | the output-stationary overlay and its validation scope (not built in Cereals v1, which removes `SYS.STEP`) |
| [Simulator ISA coverage](../simulator_isa_coverage.md) | what the Python and C++ simulators model |
| [Glossary](glossary.md) | the terms used across the site |
| [FAQ](faq.md) | short answers to common questions |
| [Media gallery](../visualizations.md) | every animation, the facts it shows, and how to regenerate it |
| [References](references.md) | the works cited on this site |

The documentation tests (`make test-docs`) check the worked encodings, the architectural parameters and
the register map on these pages against `hardware/rtl/`, the simulator and the FPGA block design. When
the reference and the RTL disagree, the RTL is authoritative.
