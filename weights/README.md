# Model Weights & Training Feature Tables (weights/)

Because 5 PyTorch checkpoints exceed GitHub's 100 MB single-file git limit (~106 MB each), all 11 files (786.29 MB total) are hosted on **GitHub Releases 1.0.0** as weights.zip:

- Release Page: https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389/releases/tag/v1.0.0
- Direct Download: https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389/releases/download/v1.0.0/weights.zip
- weights.zip SHA-256: 6e32d201c9078f500ac7c94fec74c5416cf92bef31b77a61edd757efef315bee

### Quick Restore
From the repository root:
`ash
python download_assets.py --weights-only
`

### Included Files (11 files, 824,487,918 bytes uncompressed inside zip)
1. eo_yolo11s_1024_f1.pt (20,565,525 bytes)
2. ir_yolo11s_960_f1_v2.pt (101,506,172 bytes)
3. ir_yolo11m_p36v2_fp32polish_f1.pt (45,232,105 bytes)
4. stage2_eo_f1.pt (111,356,179 bytes)
5. stage2_ir_f1_v2.pt (111,344,351 bytes)
6. stage2_ir_f1_v4.pt (111,344,415 bytes)
7. ir_morph_v1_fold1.pt (111,371,157 bytes)
8. ir_morph_v3_raptor_fold1.pt (111,371,157 bytes)
9. gt_module_features.pkl (28,638,798 bytes)
10. gt_ir_inv_features.pkl (20,240,252 bytes)
11. p1_micro_train_feats_seed20261127.pkl (51,516,261 bytes)
