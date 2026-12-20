# Public COD Benchmark Inputs

The `.ins` and `.hkl` files in this directory are metadata-only structure-solution inputs derived
from public-domain entries in the **Crystallography Open Database (COD)**
(https://www.crystallography.net/cod/, CC0 1.0 Universal Public Domain Dedication):

| Directory | COD ID | Composition (`SFAC`) | Space Group | Description |
| --- | --- | --- | --- | --- |
| `1565985/` | `1565985` | `C H Cu N O` | $P\bar{1}$ | Cu(II) metal-organic complex |
| `1560235/` | `1560235` | `C H N O` | $P\bar{1}$ | Light-atom organic small molecule |
| `1565987/` | `1565987` | `C H N O Zn` | $P\bar{1}$ | Zn(II) complex |

These files contain **no atomic coordinates** (no reference answers) and are provided solely to
allow out-of-the-box testing of initial phasing, iterative skeleton reconstruction, finishing,
and 3D electron-density visualization in the AutoCryst Workbench.
