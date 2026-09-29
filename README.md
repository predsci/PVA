# PVA | PyVisual Application

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**PVA** (PyVisual Application) is a desktop application for exploring
three-dimensional simulation output on spherical grids, developed and maintained by
[Predictive Science Inc. (PSI)](https://www.predsci.com/). It is a node-graph front
end over [pyvisual](https://github.com/predsci/pyvisual), PSI's thin layer on
[PyVista](https://docs.pyvista.org/) for data in spherical coordinates: readers feed
slices and filters, tracers follow magnetic field lines, and plot nodes send the
results to a live 3-D viewport. Change a parameter and only the affected part of the
graph recomputes. PVA is tuned for PSI's data ecosystem (**psi-io**, **mapflpy**,
MAS and POT3D output), also reads HDF, CSV and in-situ spacecraft data, and renders
screenshots, animations, glTF scenes and standalone HTML from the desktop or
headless from the command line.

Installers for macOS and Linux, the User Guide, a tutorial, the node reference and a
library of stock templates are published on the
[PVA documentation site](https://www.predsci.com/doc/PVA/). To run from source,
create the conda environment from `environment.yml` and start the application with
`python -m _pva.run`. Please direct questions and issues to the
[issue tracker](https://github.com/predsci/PVA/issues) or the
[feedback page](https://www.predsci.com/doc/PVA/feedback/), or
[contact](https://www.predsci.com/portal/contact.php) Predictive Science Inc.
directly.

---

[Predictive Science Inc.](https://www.predsci.com/) |
[Documentation](https://www.predsci.com/doc/PVA/) |
[Download](https://www.predsci.com/doc/PVA/download/) |
[User Guide](https://www.predsci.com/doc/PVA/guide/) |
[Tutorial](https://www.predsci.com/doc/PVA/tutorial/) |
[Changelog](https://www.predsci.com/doc/PVA/changelog/)
