# PSI color palettes

The 36 `.dat` files here are copied verbatim from Predictive Science's PSI
tools install, `$PS_TOOLS_HOME/color_palettes/rgb/*.dat` (as read at runtime
by `psipytools/util/psipals.py`), so the maps it builds — `psi_blue_red`, the
AIA/EIT instrument palettes, etc. — are available in this project without a
PSI tools install on the deploy machine.

Each file is 256 rows of `R G B` integers, 0-255. Per that install's `NOTES`
file (one level up from `rgb/`):

> Some of the color palettes have their RGB values modified in the first and
> the last colors. This is to make the rendering consistent with the IDL
> routine and Predictive Science's `movie` tool, which ignore the first and
> the last colors. An identical rendering process is also used in Predictive
> Science's SolarView. In IDL, the first and the last colors are used for the
> background and the text colors respectively.

`base/colormaps.py`'s `_psi_category` drops the first and last rows before
building each `matplotlib.colors.LinearSegmentedColormap`, matching that
rule. Each map is registered under `psi_<stem>` (e.g. `blue_red.dat` ->
`psi_blue_red`) — the `psi_` prefix matches what `psipals.py` itself uses, so
names already baked into scripts and saved sessions stay valid — plus its
`_r` reversed twin, mirroring the "SunPy instruments" category's own `_r`
registration.
