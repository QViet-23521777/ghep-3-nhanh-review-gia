# So model ghép 3 nhánh trên Hollenbeck đã dịch

Quy tắc: `bao_cao/PLAN_ghep_hoc_hollenbeck.md`. Review có nhãn tay: train 5,231, val 1,670, test 1,622; tỉ lệ giả trên test 61.0%.

| Model | PR-AUC val | PR-AUC test (CI 95%) | ROC-AUC test | Precision | Recall |
|---|---|---|---|---|---|
| LR **(tốt nhất theo val)** | 0.946 | 0.936 [0.893; 0.968] | 0.913 | 0.88 | 0.89 |
| MLP | 0.945 | 0.939 [0.892; 0.971] | 0.917 | 0.87 | 0.90 |
| SVM | 0.941 | 0.941 [0.898; 0.972] | 0.918 | 0.90 | 0.86 |
| ExtraTrees | 0.928 | 0.934 [0.889; 0.967] | 0.910 | 0.82 | 0.93 |
| XGBoost | 0.919 | 0.925 [0.859; 0.970] | 0.899 | 0.84 | 0.91 |
| LightGBM | 0.914 | 0.918 [0.851; 0.965] | 0.892 | 0.81 | 0.93 |
| RandomForest | 0.911 | 0.936 [0.884; 0.970] | 0.911 | 0.83 | 0.94 |
| HistGB | 0.908 | 0.917 [0.846; 0.966] | 0.892 | 0.82 | 0.91 |
| KNN | 0.898 | 0.922 [0.873; 0.958] | 0.894 | 0.80 | 0.92 |
| NaiveBayes | 0.854 | 0.858 [0.799; 0.907] | 0.822 | 0.78 | 0.84 |
| bang_tay | 0.650 | 0.676 [0.598; 0.748] | 0.604 | 0.61 | 1.00 |
| chi_so_sao | 0.615 | 0.663 [0.581; 0.739] | 0.600 | 0.67 | 0.92 |
| chenh_san_pham | 0.548 | 0.666 [0.560; 0.787] | 0.612 | 0.61 | 0.96 |

## LR hơn mốc (hiệu PR-AUC test, CI 95%)

- chi_so_sao: [+0.213; +0.340]
- bang_tay: [+0.203; +0.322]
- chenh_san_pham: [+0.158; +0.352]

## Bỏ từng nhánh (LR)

- bỏ comment: PR-AUC test 0.937, đủ − bỏ [-0.004; +0.002]
- bỏ hoat_dong: PR-AUC test 0.919, đủ − bỏ [+0.002; +0.038]
- bỏ san_pham: PR-AUC test 0.846, đủ − bỏ [+0.051; +0.134]

## Nhãn sản phẩm (phụ): 200 SP test
AUC LR 0.889 | AUC chenh (SP ≥ 20 comment) 0.557
