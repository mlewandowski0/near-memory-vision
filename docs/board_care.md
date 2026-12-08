# KV260 board care

The KV260 is a long-lived lab instrument, and its microSD card is the part that wears out.
The first card failed on 2 October 2026, after weeks of builds and campaigns had filled it
to 97%. It returned write I/O errors at the first sector of the root partition, the ext4
journal aborted, and after the next restart the board could no longer mount its root
filesystem (`results/fvit_fabric/LOG.md`). A reflash did not take: the card had locked
itself read-only. The FPGA itself lasts as long as it stays cool and runs only signed-off
images at their recorded clocks.

These rules apply to every session, by people and by agents. `AGENTS.md` repeats the
binding ones.

## Health check

`tools/fpga/board/health_check.sh` reads the board's state and writes nothing to it. Run
it from the workstation at the start and end of every session:

```bash
ssh ubuntu@10.42.0.96 'bash -s' < tools/fpga/board/health_check.sh
```

Each line is `OK`, `INFO`, `WARN` or `FAIL`, and the exit status is 1 if any line is
`FAIL`. Do not build or run anything while a line says `FAIL`.

| Check | WARN | FAIL | Why |
|---|---|---|---|
| Root filesystem | — | mounted read-only | ext4 remounts read-only after a write error |
| ext4 error count | unreadable | above 0 | errors the filesystem has recorded |
| Space used on `/` | 60% | 70% | see [Space](#space) |
| Kernel log since boot | previous shutdown was unclean | card I/O or ext4 errors | the first sign of a failing card |
| AMS temperatures (PS, PL, remote) | 70 °C | 80 °C | see [Temperature and fan](#temperature-and-fan) |
| Fan | `fancontrol` stopped, fan at full speed | `fancontrol` stopped otherwise | the fan no longer follows temperature |
| Kernel packages | not held | — | see [Software changes](#software-changes) |
| Automatic updates | enabled | — | they write to the card and change software unannounced |

It also reports the kernel build, the card's identity and manufacture date, the board's
input power, whether the driver is loaded, the size of the system logs and the largest
directories in `/home/ubuntu`. Thresholds can be overridden
(`ssh ubuntu@10.42.0.96 'DISK_FAIL=75 bash -s' < …`), but only with the reason written in
the session log.

## Session routine

Before:

1. Run the health check and stop on `FAIL`.
2. Make sure no other accelerator client is running: one client at a time.
3. Load the image with its hash and clock checks. For the deployed Cereals v1 image use
   `tools/fpga/board/cereals_v1/load.sh` (after `stage.sh` and `build.sh`; see
   `hardware/fpga/release_cereals_v1_2026_10_25/README.md`). For the legacy 48 × 48 image use
   `tools/energy/board/load_image.sh` or step 4 of
   `hardware/fpga/release_200mhz_2026_09_30/QUICKSTART.md`.

During:

- Write traces, high-rate logs and throwaway build trees to `/tmp`, which the
  [one-time setup](#one-time-setup-of-a-fresh-card) puts in RAM (2 GB tmpfs). Check with
  `findmnt /tmp` (type `tmpfs`). Copy to the card only the results you keep.
- Do not use `/dev/shm` as a workspace. `systemd-logind` (`RemoveIPC=yes`, the Ubuntu
  default) deletes everything the `ubuntu` user owns there when that user's last session
  ends, which is after every non-interactive `ssh` command. A source tree staged there
  vanished between two commands on 3 October 2026. `/tmp` is not cleaned at logout; it
  empties at reboot, so copy results off before one.
- On long campaigns, log temperatures and fan PWM at 1 Hz, as
  `tools/energy/board/e0_session.sh` does in `side.csv`, and stop if any sensor reaches
  80 °C.

After:

1. Copy raw results, logs and binary hashes to `build/<task>/` on the workstation, and
   check the copy (sizes or hashes).
2. Delete the board workspace once the copy is checked. Keep only the release directory and
   one active workspace.
3. If the board will sit idle until the next day or longer, unload the image
   (`tools/fpga/board/cereals_v1/unload.sh` for Cereals v1, step 6 of the 30 September
   release's `QUICKSTART.md` for the 48 × 48 image) or shut it down with `sudo poweroff`.
4. Run the health check again.

## Protecting the microSD card

### Space

Keep `/` below 70% full. Many cards spread writes only over their free blocks, so on a
nearly full card almost every write lands on the same small region of flash, which wears
out first. On the current 16 GB card (14 GB root filesystem), 70% is about 10 GB.

### Write volume

- The workstation is the source of truth and the board is scratch space. Nothing exists
  only on the board at the end of a session.
- Build once per source change. Reuse binaries whose source hash has not changed.
- Put high-rate output in `/tmp` (RAM after the one-time setup, not `/dev/shm`; see
  [During](#session-routine)), and keep system logs capped
  ([one-time setup](#one-time-setup-of-a-fresh-card)).

### Power

Cutting power while the card is writing can corrupt it.

- Shut down with `sudo poweroff`, and power off before inserting or removing the card.
- Run `sync` before anything that may hang the board, such as a new driver or an untested
  sysfs setting.
- If the board hangs, try SSH, then the serial console (115200 baud), before cutting power.
  Note any power cut in the session log; the next health check reports the unclean
  shutdown.
- Never enable the INA260 IIO buffer (`/sys/bus/iio/…/buffer`); it hung the board on
  2 October 2026. Read power through hwmon (`tools/energy/board/ina260_logger.py`).

### When the card reports errors

If the health check shows card or ext4 errors, or `/` turns read-only:

1. Stop writing to the board.
2. While the system still runs, copy anything not yet on the workstation over SSH.
3. Do not run fsck and do not reboot: a failing card may never boot again.
4. Tell the user, and replace the card.

A failing card often locks itself read-only: writes appear to succeed but change nothing.
Reflashing it fails verification (Raspberry Pi Imager logs a hash that differs from the
image's), and the board keeps booting the old system. Image it for data recovery with
`dd`, mount the root partition with `-o ro,noload`, and retire the card.

### Cards and backups

Use a high-endurance card (sold for dashcams and security cameras), 64 GB or larger, and
keep a spare. Once a fresh setup works, shut the board down and save a golden image on the
workstation so a failed card costs minutes instead of a reinstall:

```bash
# card in the workstation's reader; check the device name with lsblk
sudo dd if=/dev/sdX bs=4M status=progress | zstd -T0 -o build/kv260-golden-$(date +%F).img.zst
# restore onto a card of the same size or larger
zstd -dc build/kv260-golden-YYYY-MM-DD.img.zst | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
```

After flashing an Ubuntu image, check the card before booting it: remove and reinsert it,
then `xzcat <image>.img.xz | sudo cmp - /dev/sdX` must stop with `EOF on -`. Skip
Raspberry Pi Imager's OS customisation, which edits the boot partition and makes this
comparison fail.

## Protecting the FPGA and the board

### Temperature and fan

- The KV260 is specified for 0–35 °C room temperature, with active cooling for up to 15 W
  (AMD DS986). The commercial-grade K26 module allows an 85 °C junction temperature,
  measured by the on-chip System Monitor (AMD DS987); this page uses that lower limit.
- `fancontrol` drives the fan from the PS temperature: minimum speed below 35 °C, full
  speed at 45 °C (`/etc/fancontrol`). Never stop the fan or `fancontrol`, including for
  power measurements.
- Keep the heatsink and fan unobstructed and free of dust. Do not run the board in a closed
  box or next to a heat source.
- The board idles at about 28 °C. Above 70 °C, improve airflow before the next campaign.
  At 80 °C, stop and find the cause.

### Clocks and images

- Load only images whose timing closed and whose hashes are recorded:
  - the Cereals v1 release of 25 October 2026 (`cereals_lv1_200mhz`) at 200 MHz array /
    400 MHz memory: +0.182 ns setup and +0.015 ns hold slack, below the repository's 0.250 ns
    guard band, accepted by the designer, validated on this one board at up to 36 °C and not
    characterised across process, voltage or temperature; its `load.sh` stops unless both PL
    clocks read 199,999,998 Hz;
  - the 30 September 2026 release (48 × 48, legacy) at 200 MHz (+0.253 ns setup slack,
    validated on this one board) or 166.67 MHz;
  - the stock starter-kit app.
- Never run the PL clocks above the signed-off rate of the loaded image, and never change
  voltages. The default driver refuses clocks above 187.5 MHz; the `module-200mhz` build
  exists only for the two 200 MHz images (the Cereals v1 kit builds it with `make module-200mhz`).
- Do not load a bitstream built for another board, whose pin assignments may drive the
  carrier's I/O wrongly, or one that failed timing.
- `fpgautil` changes the PL only until the next reboot. Never reprogram the boot firmware
  in QSPI unless the task requires it, and record firmware hashes when it does.

### Idle time and handling

- A configured CEREALS bitstream adds about 0.6 W even when idle. Unload it at the end of a
  working day, and shut the board down if it will be unused for several days.
- Power off before connecting anything to the camera or PMOD connectors. USB and Ethernet
  can be plugged in while the board runs.
- Use the supplied 12 V adapter, and touch a grounded surface before handling the board.

## Software changes

The board's software changes only on purpose and is recorded when it does. A kernel change
breaks the driver (it is built for one kernel) and changes the host side of every timing.
Automatic updates also write hundreds of megabytes to the card per kernel.

- Hold the kernel packages, and keep automatic updates off.
- Between campaigns, update by hand with `sudo apt-get update && sudo apt-get upgrade`.
  `apt-get upgrade` never installs a new kernel. Remove unused kernels with
  `sudo apt-get autoremove --purge`.
- After a kernel change: rebuild the driver, record its hash, update the expected hash in
  `tools/energy/board/load_image.sh` and `tools/energy/board/e0_session.sh`, and note the
  change in the next session log.

## One-time setup of a fresh card

After flashing Canonical Ubuntu 22.04 for Kria and logging in as `ubuntu`:

```bash
# 1. Build tools, the device-tree compiler and fpgautil
sudo apt-get update
sudo apt-get install -y build-essential device-tree-compiler fpga-manager-xlnx

# 2. Headers for the running kernel, then hold the kernel
sudo apt-get install -y linux-headers-$(uname -r)
sudo apt-mark hold linux-xilinx-zynqmp linux-image-xilinx-zynqmp linux-headers-xilinx-zynqmp

# 3. Stop automatic updates and snap refreshes
sudo systemctl disable --now unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer
sudo snap remove --purge lxd
sudo snap refresh --hold

# 4. Cap system logs, keep /tmp in RAM, stop recording file access times
sudo mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nSystemMaxUse=100M\n' | sudo tee /etc/systemd/journald.conf.d/50-size.conf
sudo cp /usr/share/systemd/tmp.mount /etc/systemd/system/ && sudo systemctl enable tmp.mount
sudo sed -i 's/discard,errors=remount-ro/noatime,discard,errors=remount-ro/' /etc/fstab
sudo reboot
```

The Kria image ships kernel 5.15.0-1027. The 30 September 2026 release and all results up
to 2 October 2026 used 5.15.0-1079 #83. When new timings must be comparable with those
results, install that kernel before step 2:
`sudo apt-get install -y linux-image-5.15.0-1079-xilinx-zynqmp linux-headers-5.15.0-1079-xilinx-zynqmp`,
then reboot and check `uname -rv`.

Finally, run the health check (every line should be `OK` or `INFO`) and save a golden image.

## If something goes wrong

| Symptom | What to do |
|---|---|
| The health check reports card or ext4 errors | [When the card reports errors](#when-the-card-reports-errors) |
| A program times out or hangs | Unload and reload the image (`tools/fpga/board/cereals_v1/unload.sh` and `load.sh`; for the 48 × 48 image, its release `QUICKSTART.md`, troubleshooting). Do not power-cycle |
| The board stops responding | SSH, then the serial console, then a power cut as the last resort, noted in the session log |
| Boot stops after `async_tx: api initialized` | The root filesystem did not mount. Serial shows only kernel messages because the kernel command line ends with `console=tty1`; the initramfs and its rescue shell are on the DisplayPort monitor. Treat it as a card failure |
| Any temperature at 80 °C or above | Stop, unload the image, check the fan and airflow |
