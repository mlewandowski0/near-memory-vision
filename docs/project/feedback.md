# Give feedback

We are sharing Cereals early to find out whether it is useful to people who build in-sensor and embedded vision systems. Short answers to any of the questions below help a great deal.
{: .lead }

## What we would most like to know

**For vision and robotics researchers**

1. Which of your algorithms would you want to run on a fabric like this? What stops you today?
2. Is 1,024 bits per pixel the right order of magnitude for the state your algorithms keep?
3. Is the programming model (one instruction stream, NEWS, predicates, explicit bit widths) one you
   would write code for, or would you need a compiler first?
4. Would you use the simulator on its own, without a board?

**For computer architects**

5. Is the memory-first argument convincing: wide shared memories, 1-bit PEs, shared MAC lanes?
6. What would you change in the [evaluation](../results/index.md) to make it more convincing?
7. Is the [memory vs parallelism](../results/memory-vs-parallelism.md) study asking the right
   question?

**For everyone**

8. Where did these pages lose you? Which explanation or animation was unclear?
9. What is missing that you expected to find?

## How to reply

Open an issue or a discussion in the repository, or simply reply to the message that brought you here.
Pointers to related work we have missed are especially welcome.

!!! info "Status"
    This site follows a paper that is in preparation. Numbers and text are kept in step with it; the
    [limitations](limitations.md) page lists what is not done.
