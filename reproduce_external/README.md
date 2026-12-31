# Reproduce the paper's screening statistics and external regional-score comparisons

For the complete paper workflow, run `python reproduce_paper.py --out reproduced/paper` from the repository root. The commands below are standalone checks run from this directory. They cover the internal F estimates, the regional contrasts in Fig. 23a–b and Supplementary Fig. S1. The complete four-panel figure, the comparison with matched random sampling, and the three manual practitioner rounds are described in [the screening results](../results/screening/README.md).

```powershell
python -m pip install -r requirements.txt
python reproduce.py --out reproduced
python within_setting_control.py data/internal_primary_scores.csv --out reproduced/s1
python plot_within_setting.py reproduced/s1/screening_by_setting.csv --out reproduced/s1/Figure_S1
```

`reproduce.py` verifies the internal F estimates and the paired C, F, N, and S contrasts for Figure 23 using frozen tables from 120 sources and 720 reconstructions. The S1 scripts rebuild Supplementary Fig. S1 from 2,158 complete internal cases, with a 36-image review budget in each of the six generation settings. The analyses use coded source groups and frozen scores. They do not require image folders, model weights, or a GPU.
