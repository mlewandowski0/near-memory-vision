# The board's compiler on the workstation: Ubuntu 22.04's g++-aarch64-linux-gnu (11.4.0-1ubuntu1~22.04), the same
# GCC version as the KV260's native g++ 11.4.0 that built the measured binary. `make cross-image` builds it.
FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++-aarch64-linux-gnu && rm -rf /var/lib/apt/lists/*
