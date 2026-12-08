"""Write both CNN reports and their index: ``build/readable/cnns/{README.md, mnist/REPORT.md, retine/REPORT.md}``.

    PYTHONPATH=simulation:software/common .venv/bin/python software/cnns/readable/make_reports.py [--digits 1000]

``--digits``: how many MNIST test digits the functional check runs through each readable program (default 1,000;
about a minute per network).
"""

from __future__ import annotations

import argparse

import cnn_common
from mnist import make_report as mnist_report
from mnist import program as mnist_program
from readable import paths, report
from retine import make_report as retine_report
from retine import program as retine_program


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--digits", type=int, default=1000)
    args = ap.parse_args()
    written = [mnist_report.main(args.digits), retine_report.main(args.digits)]
    doc = report.Report("Readable CNN programs on Cereals v1")
    doc.para("The two small CNNs of the paper, run on the 60 x 60 Cereals v1 array without the MAC lanes, as "
             "readable programs (`software/cnns/readable/`) whose words equal the programs measured on the KV260.")
    rows = []
    for name, mod, net, path in (("MNIST CNN (Bose et al. 2020, two-layer)", mnist_program, "bose2l", written[0]),
                                 ("RETINE CNN (Lepecq et al. 2023)", retine_program, "retine", written[1])):
        record = cnn_common.load_deployed(net)
        rows.append([f"[{name}]({path.parent.name}/REPORT.md)", f"`{net}`", len(record["launches"]),
                     record["model_cycles_total"]])
    doc.table(["Network", "Internal name", "Launches", "Modelled array cycles per inference"], rows, align="llrr")
    out = paths.out_dir("cnns") / "README.md"
    doc.write(out)
    for path in (*written, out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
