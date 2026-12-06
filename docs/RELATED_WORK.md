# Related Work Map

| Work | Relation | How MetaAudit Relates |
|---|---|---|
| Angelopoulos et al., *Prediction-powered inference*, Science 2023 | PPI framework | finite-population, design-based audit of a fixed dataset |
| Angelopoulos, Duchi & Zrnic, *PPI++*, 2023 | power tuning (λ) | Laplace-smoothed SE for rare binary defects; small-n validity study |
| Boyeau et al., *AutoEval Done Right*, 2024 | PPI for model evaluation with synthetic labels | data-quality certification, not model ranking |
| Fisch et al., *Stratified PPI for hybrid LM evaluation*, NeurIPS 2024 | stratified PPI | we evaluate stratified designs for lot certification and under manipulation |
| Zrnic & Candès, *Active statistical inference*, ICML 2024 | choose which items to label | active_ppi (H10) |
| Zrnic & Candès, *Cross-prediction-powered inference*, 2024 | cross-fitting learned predictors | xppi ensembles of several LLM judges (H9) |
| Waudby-Smith & Ramdas, *Estimating means by betting*, JRSS-B 2024 | anytime-valid confidence sequences | sequential lot certification with rectified values (H11) |
| Dorner, Nastl & Hardt, *Limits to scalable evaluation at the frontier*, ICLR 2025 (`arXiv:2410.13341`) | upper bounds on judge-driven savings (≈2×) | our ESS results should be interpreted against this bound |
| Zheng et al., *Judging LLM-as-a-judge with MT-Bench*, NeurIPS 2023 | MT-Bench human votes, judge biases | second real-human domain |
| Wang et al., *HelpSteer2*, 2024 | dataset | primary population |
| Raina et al., EMNLP 2024; Shi et al. (JudgeDeceiver), CCS 2024 | attacks on LLM judges | consequence for dataset-level estimates and certificates, and an estimator that stays valid |
| Hines et al., *Spotlighting*, 2024 | prompt-level defense | applied to auditor prompts |
| Dawid & Skene 1979; Särndal et al. 1992 | annotator EM; model-assisted estimation | classical design-based and latent-class foundations |
