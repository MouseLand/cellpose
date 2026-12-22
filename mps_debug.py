import torch, numpy as np
from pathlib import Path
from cellpose import models, io

img = io.imread_2D(Path.home() / ".cellpose/data/2D/rgb_2D_tif.tif")
for dev in ["cpu", "mps"]:
    for bf16 in [True, False]:
        m = models.CellposeModel(gpu=(dev == "mps"), device=torch.device(dev),
                                 pretrained_model="cpsam", use_bfloat16=bf16)
        masks, flows, _ = m.eval(img)
        cp = flows[2]
        print(dev, "bf16" if bf16 else "fp32", "masks:", masks.max(),
              "cellprob min/max:", float(np.nanmin(cp)), float(np.nanmax(cp)),
              "nan:", int(np.isnan(cp).sum()))