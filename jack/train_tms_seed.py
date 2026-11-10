import runpy
import sys

import param_decomp.experiments.tms.configs as configs

seed = int(sys.argv[1])
_TMSTrainConfig = configs.TMSTrainConfig
configs.TMSTrainConfig = lambda **kw: _TMSTrainConfig(**{**kw, "seed": seed})
runpy.run_path("param_decomp/experiments/tms/train_tms.py", run_name="__main__")
