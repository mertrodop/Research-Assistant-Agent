# Verified scientific knowledge ledger

Termination: Round 6 is the safety ceiling. All consequential investigations have been completed: quantitative performance gaps are characterized (F00042, F00043), ATTI evidence is critically evaluated (F00049), the spurious-correlation claim is assessed as unsupported (F00047), the binarization threshold ambiguity is documented (F00048), and the binary-to-continuous mapping is confirmed absent from supplied sections (A00004). Remaining open questions (Q0004, Q0006, Q0011, Q0017, Q0019, Q0023) concern details deferred to appendices or external references not available in the supplied sections, and further retrieval is not feasible within the current source scope.

Stage I facts are provisional source-grounded author statements. Stage II verification is LLM-based, not independent scientific validation.

## Active knowledge
### F00001 — extracted (checker_supported_provisional)
Concept bottleneck models (CBMs) aim to improve model interpretability by predicting human-level concepts in a bottleneck within a deep learning model architecture, but the concept-to-target (CTT) portion either remains black-box or is simplified to a linear model at the cost of prediction performance.
Evidence / inherited premise evidence: S002:L16–16, S003:L22–22
Premises: —

### F00002 — extracted (checker_supported_provisional)
CBMs can functionally be decomposed into two models: an input-to-concept (ITC) model and a concept-to-target (CTT) model. Prior CBM work typically uses a linear CTT model for interpretability, which limits the expressivity of the overall CBM and hurts downstream performance that requires capturing more complex relationships between concepts.
Evidence / inherited premise evidence: S003:L22–22
Premises: —

### F00003 — extracted (checker_supported_provisional)
The authors propose distilling the CTT portion of a CBM with a Fast Interpretable Greedy Sum-Trees (FIGS) model, creating FIGS-BD, which allows practitioners to understand CTT CBM predictions as a sum of contributions depending on interactions of concepts, and adaptively proposes and ranks concepts of highest priority for intervention.
Evidence / inherited premise evidence: S002:L16–16, S003:L24–24
Premises: —

### F00004 — extracted (checker_supported_provisional)
In the FIGS-BD distillation process, the original concept predictions are binarized using a threshold of >0, and the FIGS-BD student is distilled using the binary concepts and the teacher's target outputs.
Evidence / inherited premise evidence: S003:L30–30, S007:L47–47
Premises: —

### F00005 — extracted (checker_supported_provisional)
In the adaptive test-time intervention (ATTI) process, the FIGS-BD student ranks concept interactions for a particular sample; the practitioner intervenes on the highest-ranked concepts, and the corrected binary concept values are mapped back to the original concept representation for the CTT model.
Evidence / inherited premise evidence: S003:L31–31
Premises: —

### F00006 — extracted (checker_supported_provisional)
Xu et al. (2024) propose energy-based CBMs to address limitations of CBMs in capturing nonlinear interactions, and similarly recognize the lack of a principled approach to test-time intervention.
Evidence / inherited premise evidence: S005:L37–37
Premises: —

### F00007 — extracted (checker_supported_provisional)
In knowledge and model distillation, a compact student model is trained on the predictions of a larger, more complex teacher model to improve inference speed, computation, or interpretability while maintaining competitive predictive performance.
Evidence / inherited premise evidence: S006:L41–41
Premises: —

### F00008 — extracted (checker_supported_provisional)
The FIGS-BD method modifies the original FIGS algorithm by restricting the maximum depth of the trees learned to maintain interpretability and introduces a multi-output variant to distill the soft-labels (target logits or probabilities) of CTT CBMs.
Evidence / inherited premise evidence: S007:L45–45
Premises: —

### F00009 — extracted (checker_supported_provisional)
The FIGS composition of a flexible yet upper-bounded number of trees and rules is inherently interpretable, allowing practitioners to understand predictions as a sum of interactions between concepts.
Evidence / inherited premise evidence: S007:L45–45
Premises: —

### F00010 — extracted (checker_supported_provisional)
In traditional CBMs, predicted concepts are often logits, which are highly uninterpretable and bring unnecessary uncertainty to practitioners. A binary 'on' or 'off' representation alleviates this uncertainty and lack of interpretability.
Evidence / inherited premise evidence: S007:L47–47
Premises: —

### F00011 — extracted (checker_supported_provisional)
CBM predicted concepts can be binarized with either data-driven thresholds (minimizing distance between true concepts) or interpretable thresholds (>0).
Evidence / inherited premise evidence: S007:L47–47
Premises: —

### F00012 — extracted (checker_supported_provisional)
Predicting targets from binary concepts constitutes learning a Boolean function f: {0,1}^d → R. All Boolean functions can be expressed as Fourier series, but learning this Fourier series exactly requires exponential samples and time. FIGS-BD instead greedily approximates f by constructing a sum of shallow trees.
Evidence / inherited premise evidence: S007:L53–59
Premises: —

### F00013 — extracted (checker_supported_provisional)
The experiments use two CV datasets: Caltech-UCSD Birds-200-2011 (CUB) and TravelingBirds (a variant of CUB where image backgrounds associated with each bird class are changed from train to test time, introducing distribution shift). Both have a high number of classes.
Evidence / inherited premise evidence: S008:L63–63
Premises: —

### F00014 — extracted (checker_supported_provisional)
The experiments use two NLP datasets: AGNews (topic classification) and CEBaB restaurant reviews (regression task). These datasets are deemed to have complicated concept interactions that could not be captured by a linear CTT model in previous TBM work.
Evidence / inherited premise evidence: S008:L63–63
Premises: —

### F00015 — extracted (checker_supported_provisional)
For CV tasks, CBMs (Koh et al., 2020) are used as teacher models. For NLP tasks, LLM-based Text Bottleneck Models (TBMs) (Ludan et al., 2024) are used. A TBM is also a CBM, but is referred to as TBM in NLP sections to differentiate from CBMs in CV tasks.
Evidence / inherited premise evidence: S008:L63–65
Premises: —

### F00016 — extracted (checker_supported_provisional)
On the CUB dataset, the best teacher model (CBM Linear) achieves 79.8% test accuracy, while FIGS-BD achieves 75.9% and XGBoost achieves 75.9%.
Evidence / inherited premise evidence: S009:L75–76
Premises: —

### F00017 — extracted (checker_supported_provisional)
On the TravelingBirds dataset, the best teacher model (CBM Linear) achieves 51.8% test accuracy, while FIGS-BD achieves 47.9% and XGBoost achieves 47.7%.
Evidence / inherited premise evidence: S009:L77–78
Premises: —

### F00018 — extracted (checker_supported_provisional)
On the AGNews dataset, the best teacher model (TBM Transformer) achieves 89.6% test accuracy, while FIGS-BD achieves 88.8% and XGBoost achieves 88.0%.
Evidence / inherited premise evidence: S009:L79–80
Premises: —

### F00019 — extracted (checker_supported_provisional)
On the CEBaB dataset, the best teacher model (TBM Transformer) achieves 0.868 R-squared, while FIGS-BD achieves 0.871 R-squared and XGBoost achieves 0.877 R-squared. FIGS-BD generalizes better than the original CBM on this dataset.
Evidence / inherited premise evidence: S009:L69–69, S009:L81–82
Premises: —

### F00020 — extracted (checker_supported_provisional)
FIGS-BD achieves over 92.5% of the performance of its teacher CBM on the test sets of all four surveyed datasets.
Evidence / inherited premise evidence: S009:L69–69
Premises: —

### F00021 — extracted (checker_supported_provisional)
FIGS-BD performs closely with XGBoost on CUB and CEBaB, and outperforms XGBoost on AGNews and TravelingBirds despite being smaller (significantly fewer rules) and more interpretable. XGBoost fits a separate model for each class, while FIGS-BD fits a single multi-output model.
Evidence / inherited premise evidence: S009:L69–69
Premises: —

### F00022 — extracted (checker_supported_provisional)
CUB and TravelingBirds have a fairly linear CTT relationship, while for AGNews and CEBaB, complex Transformer models capture the CTT relationship best, necessitating distillation to improve interpretability and prediction understanding.
Evidence / inherited premise evidence: S009:L69–69
Premises: —

### F00023 — extracted (checker_supported_provisional)
The adaptive test-time intervention (ATTI) task is defined as: a human is allowed to intervene on a small number of concepts for a given test example, and the goal is to adaptively rank the most important concepts for a human to validate before prediction.
Evidence / inherited premise evidence: S010:L90–90
Premises: —

### F00024 — extracted (checker_supported_provisional)
The FIGS-BD ATTI ranking constructs a sample-specific ranking of concepts based on the highest variance of absolute predictions (across the target dimension) along the path from where the concepts are identified that the sample falls down in the tree.
Evidence / inherited premise evidence: S010:L92–92
Premises: —

### F00025 — extracted (checker_supported_provisional)
For linear CTT portions, the ATTI ranking is based on the highest variation of absolute values of the product of fitted coefficients and predicted concept values. The authors believe higher variance across the target dimension represents 'volatile' contributions that are most important to intervene on.
Evidence / inherited premise evidence: S010:L92–92
Premises: —

### F00026 — extracted (checker_supported_provisional)
On CUB and TravelingBirds, FIGS ATTI yields faster accuracy improvements than Linear ATTI and Random selection at low intervention budgets. Random selection eventually approaches or slightly exceeds FIGS at high intervention budgets, while Linear ATTI performs worse than both.
Evidence / inherited premise evidence: S010:L88–88
Premises: —

### F00027 — extracted (checker_supported_provisional)
In an ablation comparing CBM FIGS + FIGS ATTI vs CBM Linear + Linear ATTI on CUB and TravelingBirds, the FIGS-BD CTT model quickly surpasses the linear model with practitioner interventions. In as few as 3 interaction interventions for CUB and 1 for TravelingBirds, the FIGS-BD CTTs outperform linear CTTs.
Evidence / inherited premise evidence: S007:L51–51, S010:L96–96
Premises: —

### F00028 — extracted (checker_supported_provisional)
On TravelingBirds, FIGS-BD requires far fewer interventions (7) to reach the same accuracy as the maximum intervened (30) linear model, potentially further disentangling the detrimental spurious correlation that was propagated into the original linear CTT model.
Evidence / inherited premise evidence: S010:L96–96
Premises: —

### F00029 — extracted (checker_supported_provisional)
The ablation highlights the impact of editing with binary values (rather than with predicted training data quantiles) and the effectiveness of FIGS ATTI.
Evidence / inherited premise evidence: S010:L96–96
Premises: —

### F00030 — extracted (checker_supported_provisional)
On the combined AGNews and CEBaB experiment using the linear CTT model, FIGS ATTI has 3 uncorrectable samples, Linear ATTI has 4, and Random ATTI has 4. Three uncorrectable samples are shared by all methods, meaning FIGS uncorrectable samples are a strict subset of those from other methods.
Evidence / inherited premise evidence: S010:L100–108
Premises: —

### F00031 — extracted (checker_supported_provisional)
On AGNews and CEBaB, FIGS ATTI consistently achieves successful prediction flips with fewer iterations compared to other ATTI strategies. Linear ATTI underperforms random ATTI, suggesting that linear models struggle to recommend reliable concepts for intervention.
Evidence / inherited premise evidence: S010:L112–112
Premises: —

### F00032 — extracted (checker_supported_provisional)
AGNews and CEBaB lack human-labeled concepts. To address this, the authors manually annotated a small set of misclassified samples with concept labels, performed by three PhD students specializing in statistics or computer science.
Evidence / inherited premise evidence: S010:L110–110, S010:L116–116
Premises: —

### F00033 — extracted (checker_supported_provisional)
In a CEBaB case study, the linear CTT model misclassified a review with ground-truth rating 4 as rating 5, overemphasizing the concept 'Customer Expectations' which was not present in the review. FIGS ATTI was the only method able to correct this prediction, requiring just one intervention by identifying 'Customer Expectations', 'Overall Satisfaction', and 'Service Quality' as the most critical concepts.
Evidence / inherited premise evidence: S010:L114–114
Premises: —

### F00034 — extracted (checker_supported_provisional)
The authors attribute FIGS-BD ATTI's superior performance to its ability to identify concept interactions that are crucial in determining between two competing classes effectively for human intervention.
Evidence / inherited premise evidence: S010:L114–114
Premises: —

### F00035 — extracted (checker_supported_provisional)
Future work involves extension to post-hoc CBMs, further empirical evaluation, and counterfactual predictions with FIGS.
Evidence / inherited premise evidence: S011:L120–120
Premises: —

### F00036 — extracted (checker_supported_provisional)
All code is made available on Github at https://github.com/mattyshen/adaptiveTTI.
Evidence / inherited premise evidence: S002:L16–16, S002:L18–18
Premises: —

### F00037 — boundary (verified)
The source (S007, L45, L59) states that FIGS-BD 'greedily approximates f by constructing a sum of shallow trees' and that the composition is 'a flexible, yet upper bounded, number of trees and rules,' but does not provide: (i) the formal mathematical expression of the prediction function (e.g., f(x) = Σ_i T_i(x) with explicit tree structure), (ii) the specific greedy selection criterion (e.g., residual minimization, gain-based splitting), (iii) the specific numerical depth bound, or (iv) the architecture/loss of the multi-output variant. These details are referenced but not elaborated in the supplied sections.
Evidence / inherited premise evidence: S007:L45–45, S007:L59–59, S007:L53–59
Premises: F00008, F00009, F00012

### F00038 — extracted (verified)
The source presents two alternative binarization strategies for CBM predicted concepts: (1) data-driven thresholds that minimize the distance between true concepts, and (2) a fixed interpretable threshold of >0. Both are used as inputs to the FIGS-BD distillation pipeline alongside the teacher's predicted target logits. The source does not state a formal relationship between the two (e.g., whether one is a special case of the other, or whether they are applied in different experimental settings).
Evidence / inherited premise evidence: S007:L47–47
Premises: F00011, F00004

### F00039 — boundary (verified)
The precise mathematical formulation of the FIGS-BD ATTI ranking (Algorithm 1) and the details of the variance computation along the tree path are explicitly deferred to Appendix A.2, which is not present in the supplied sections. The main text (line 92) provides only a high-level description: 'highest variance of absolute predictions (across the target dimension) path, from where the concepts are identified, that the sample falls down.' Without Appendix A.2, the exact formula (e.g., whether variance is computed over the set of target-dimension predictions at each node along the path, or over the sequence of predictions encountered) cannot be recovered.
Evidence / inherited premise evidence: S010:L92–92
Premises: F00024, F00025

### F00040 — boundary (verified)
The paper provides no mechanistic or mathematical justification for why binary concept editing outperforms continuous (logit-based) editing. Line 96 states 'This highlights the impact of editing with binary values (rather than with predicted training data quantiles)' as an interpretive claim, and offers only a hedged hypothesis: 'potentially further disentangling the detrimental spurious correlation that was propagated into the original linear CTT model.' No ablation isolates the binary-editing mechanism from the FIGS tree structure, and no theoretical argument is provided.
Evidence / inherited premise evidence: S010:L96–96
Premises: F00029, F00028

### F00041 — boundary (verified)
The paper acknowledges that FIGS-BD 'generalizes better than the original CBM in some cases (CEBaB)' but provides no mechanism, explanation, or theoretical justification for the student outperforming the teacher. The supplied sections contain no discussion of why this inversion occurs.
Evidence / inherited premise evidence: S009:L69–69, S009:L81–82
Premises: F00019

### F00042 — derived (verified)
Quantitative performance gaps (FIGS-BD vs. best teacher): CUB (linear CTT): absolute gap 3.9 pp, FIGS-BD retains 95.1% of teacher (4.9% loss). TravelingBirds (linear CTT): absolute gap 3.9 pp, FIGS-BD retains 92.5% of teacher (7.5% loss). AGNews (complex CTT): absolute gap 0.8 pp, FIGS-BD retains 99.1% of teacher (0.9% loss). CEBaB (complex CTT, R² metric): FIGS-BD EXCEEDS teacher by 0.003 R² (100.3% of teacher, i.e., negative gap). Mean gap on linear-CTT datasets: ~6.2%; mean gap on complex-CTT datasets: ~0.3% (including one negative gap).
Evidence / inherited premise evidence: S009:L75–76, S009:L77–78, S009:L79–80, S009:L69–69, S009:L81–82
Premises: F00016, F00017, F00018, F00019, F00022

### F00043 — derived (verified)
The distillation loss is systematically LARGER on linear-CTT datasets (CUB: 4.9%, TravelingBirds: 7.5%) than on complex-CTT datasets (AGNews: 0.9%, CEBaB: −0.3%). This is counterintuitive if one expects distilling from a complex model to be harder. The pattern is consistent with the interpretation that on linear-CTT datasets the teacher (CBM Linear) is already near-optimal for the task, so FIGS-BD's tree-based inductive bias introduces a representational mismatch; on complex-CTT datasets the Transformer teacher's capacity does not translate into superior generalization, and FIGS-BD's structure provides comparable or better performance. FIGS-BD is therefore most effective (smallest loss or gain) precisely where the teacher is most complex—i.e., where the interpretability motivation for distillation is strongest.
Evidence / inherited premise evidence: S009:L75–76, S009:L77–78, S009:L79–80, S009:L69–69, S009:L81–82
Premises: F00016, F00017, F00018, F00019, F00022

### F00046 — boundary (verified)
The uncorrectable sample difference on AGNews/CEBaB (FIGS: 3, Linear: 4, Random: 4; three shared) reduces to a single-sample difference between FIGS and the other methods. Without knowing the total number of misclassified samples under test, this cannot be assessed for statistical significance. The strict-subset relationship (FIGS's uncorrectable ⊂ others') is directionally consistent with FIGS superiority but a single sample is insufficient as standalone evidence of a meaningful advantage; it is plausibly within noise for any reasonable sample size.
Evidence / inherited premise evidence: S010:L100–108
Premises: F00030

### F00047 — boundary (verified)
The paper provides no mechanistic evidence for the spurious-correlation-disentanglement claim on TravelingBirds. The sentence at L96 attributes the ATTI improvement to 'editing with binary values' and 'the effectiveness of FIGS ATTI,' then appends 'potentially further disentangling the detrimental spurious correlation' as a speculative interpretation. No correlation-structure comparison between train and test, no concept-target weight inspection, and no ablation isolating spurious-correlation removal from better concept ranking is presented. The claim is unsupported by any analysis in the supplied sections.
Evidence / inherited premise evidence: S010:L96–96
Premises: F00028, F00029

### F00048 — boundary (verified)
The paper presents both binarization strategies as available options (L47: 'data-driven (minimize distance between true concepts) or interpretable (>0) thresholds') but does not specify which was actually used in the reported experiments, provides no ablation or experimental comparison between them, and offers no sensitivity analysis or justification for preferring one over the other. The results in Table 1 (S009) report FIGS-BD performance without indicating which threshold was applied.
Evidence / inherited premise evidence: S007:L47–47, S009:L69–69
Premises: F00011, F00038

### F00049 — merged (verified)
FIGS ATTI's advantage over baseline strategies is a low-budget efficiency gain, not a ceiling improvement. Two distinct sub-claims support this: (1) Linear ATTI underperforms Random ATTI consistently across all four datasets (AGNews, CEBaB per F00031; CUB, TravelingBirds per F00026), with F00026 confirming Linear stays below both FIGS and Random at all budgets on CUB/TravelingBirds; however, F00031 does not specify budget-dependence for the Linear < Random comparison on AGNews/CEBaB, so full budget-robustness on those datasets is unestablished. (2) The FIGS advantage over Random is budget-limited: F00026 establishes that Random 'eventually approaches or slightly exceeds FIGS at high intervention budgets' but provides no specific threshold, meaning at sufficiently large budgets Random achieves equivalent or better outcomes. The practical significance of FIGS ATTI's advantage therefore depends on the intervention budget constraint, which the paper does not explicitly define as a decision criterion.
Evidence / inherited premise evidence: S010:L88–88, S010:L112–112, S007:L51–51, S010:L96–96
Premises: F00044, F00045

## Questions
### Q0001 — open (consolidated into Q0023)
The Figure 1 description in S003 specifies that concept predictions are binarized using a threshold of >0 before distillation into FIGS-BD. How sensitive is the fidelity of the FIGS-BD student to the teacher CBM (and consequently the quality of adaptive intervention recommendations) to the choice of this binarization threshold, and is >0 optimal across all four datasets or dataset-specific?
Unresolved.
Planning triage (not verified knowledge): {}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0002 — answered
The abstract states that FIGS-BD maintains 'competitive prediction performance of the CBM teacher.' What is the quantitative performance gap between FIGS-BD and the teacher CBM on each of the four datasets, and does this gap correlate with the complexity of the CTT relationships (e.g., number of concept interactions captured by the tree)?
The quantitative gaps are: CUB 3.9 pp (4.9% of teacher), TravelingBirds 3.9 pp (7.5%), AGNews 0.8 pp (0.9%), CEBaB −0.003 R² (FIGS-BD exceeds teacher). The gap does correlate with CTT complexity: it is larger on the 'fairly linear' CTT datasets (CUB, TravelingBirds; mean ~6.2% loss) and smaller or negative on the complex-CTT datasets (AGNews, CEBaB; mean ~0.3% loss). This implies FIGS-BD distillation is least effective where the teacher is already a simple linear model (the tree architecture adds unnecessary representational overhead) and most effective where the teacher is a complex Transformer (FIGS-BD matches or exceeds the teacher, delivering interpretability at no performance cost). Note: F00020's claim of 'over 92.5%' is marginally inaccurate for TravelingBirds (92.47%), but the overall characterization holds.
Planning triage (not verified knowledge): {}
Answer facts: F00016, F00017, F00018, F00019, F00020, F00022
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0003 — partial
The distillation process binarizes concept predictions using a threshold of >0 (line 30), and after intervention the corrected binary values are 'mapped back to the original concept representation for the CTT model' (line 31). What is the specific mapping function from the binary space back to the original continuous concept space, and how does this mapping affect the fidelity of the intervened prediction compared to directly modifying the original concept values?
The existence of a mapping from corrected binary values back to the original continuous concept representation is confirmed (F00005), but S007 does not specify its functional form. The section only describes the forward binarization step (threshold >0 or data-driven, L47) and the distillation objective. No inverse mapping, class-conditional mean, or other reconstruction rule is stated. The question of how this mapping affects prediction fidelity relative to directly modifying continuous values therefore cannot be answered from S007 alone.
Planning triage (not verified knowledge): {}
Answer facts: F00005, F00004, F00011
Verified negative-search sections: S010
All catalogued substantive sections searched unsuccessfully: False

### Q0004 — partial
The FIGS model is described as capturing 'a sum of contributions depending on interactions of concepts' (line 24) and is constructed via a 'Fast Greedy' procedure. What is the formal mathematical definition of the FIGS prediction function, and how does the greedy tree construction guarantee that the resulting model is both interpretable (i.e., decomposable into concept interactions) and expressive beyond a linear CTT model?
The source establishes that the FIGS-BD prediction function is a sum of shallow decision trees that greedily approximates the Boolean function f: {0,1}^d → R. Interpretability is argued qualitatively: the 'flexible, yet upper bounded, number of trees and rules' allows practitioners to 'understand predictions as a sum of interactions between concepts' (L45). Expressiveness beyond a linear model is implied by the fact that decision trees can capture non-additive interactions (e.g., AND/OR/NOT combinations of concepts), which a linear model cannot represent. However, the formal mathematical definition (explicit functional form, greedy selection criterion, stopping condition) is not provided in the supplied sections.
Planning triage (not verified knowledge): {}
Answer facts: F00009, F00012
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0005 — open (consolidated into Q0023)
The FIGS-BD framework supports two binarization strategies — a data-driven threshold (minimizing distance to true concepts) and an interpretable threshold (>0). How does the choice between these thresholds affect the approximation quality of the FIGS-BD student and the effectiveness of adaptive test-time intervention, particularly in settings where concept predictions are noisy or miscalibrated?
Unresolved.
Planning triage (not verified knowledge): {}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0006 — partial
The FIGS-BD algorithm restricts the maximum depth of trees to maintain interpretability. What specific depth bound is used, and how does this constraint affect the approximation error of the learned Boolean function f: {0,1}^d → ℝ compared to the unrestricted FIGS algorithm, especially as the number of concepts d grows?
The source confirms that FIGS-BD restricts the maximum depth of trees 'to maintain interpretability' (L45) and refers to them as 'shallow trees' (L59), but does not state a specific numerical depth bound (e.g., depth ≤ 2 or depth ≤ 3). The rationale given is interpretability: shallower trees correspond to interactions involving fewer concepts, which are more readily understood by practitioners. The effect on approximation error as d grows is not quantified in the supplied sections.
Planning triage (not verified knowledge): {}
Answer facts: F00008, F00012
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0007 — open
What specific mechanism does the energy-based formulation in Xu et al. (2024) use to capture nonlinear interactions between concepts that standard CBMs cannot, and how does this differ from the additive structure of conventional CBMs?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0008 — open
What does 'test-time intervention' specifically refer to in the context of concept-based models, and what would constitute a 'principled approach' to it as opposed to ad-hoc methods?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0009 — open
What specific architectural constraints or model families must the student model adopt to ensure that the interpretability benefit of distillation is realized, given that interpretability is a property of the student's architecture rather than a direct transfer from the teacher?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0010 — open
Under what conditions or task settings does the 'competitive predictive performance' of the distilled student model hold, and what is the typical quantified performance gap between teacher and student that the distillation literature considers acceptable?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0011 — partial
What is the specific architecture and training procedure of the multi-output variant of FIGS introduced for distilling soft-labels (target logits or probabilities) of CTT CBMs, and how does it differ from the standard single-output FIGS in terms of loss function and tree selection?
The source states that a 'multi-output variant' of FIGS is introduced 'to distill the soft-labels (i.e. target logits or probabilities) of CTT CBMs' (L45). This implies the variant outputs multiple values (one per target class) rather than a single scalar, and the distillation target is the teacher's predicted logits/probabilities rather than hard labels. However, the specific architecture (e.g., whether each tree outputs a vector, whether a separate tree is trained per output, or whether a shared trunk with output-specific heads is used) and the specific loss function (e.g., cross-entropy on logits, MSE on probabilities) are not described in the supplied sections.
Planning triage (not verified knowledge): {}
Answer facts: F00008
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0012 — open
What specific distance metric and optimization procedure are used for the data-driven binarization threshold that minimizes distance between true concepts, and how is this threshold determined in practice for each concept?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0013 — open
What is the CTT (Concept-to-Text) model referenced in previous TBM work (Ludan et al., 2024), and how does the non-linear model used in this paper differ from it in architecture and capacity to capture concept interactions?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0014 — open
How does the CBM architecture specifically handle the distribution shift in TravelingBirds (changed image backgrounds from train to test), and is the concept bottleneck mechanism the source of robustness to this shift?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0015 — partial
On the CEBaB dataset, FIGS-BD (student) achieves 0.871 R-squared while its teacher TBM Transformer achieves 0.868 R-squared, meaning the student outperforms the teacher. What mechanism in the FIGS-BD distillation procedure enables the student to exceed the teacher's test performance, and is this consistent with the theoretical guarantees of the distillation framework?
The paper does not provide a mechanism for the student-teacher inversion on CEBaB; it merely observes the phenomenon. The 'over 92.5%' framing is technically consistent (0.871/0.868 ≈ 100.3% > 92.5%) but implies the student is always below the teacher, which CEBaB contradicts. From standard distillation theory, a student trained to mimic a teacher is not expected to exceed it; student-teacher inversion is empirically documented in ML but typically attributed to the student's inductive bias acting as an implicit regularizer or the teacher overfitting to training data. The paper offers no such explanation.
Planning triage (not verified knowledge): {}
Answer facts: F00019, F00020
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0016 — open
The text states FIGS-BD is 'smaller (significantly fewer rules)' than XGBoost, yet achieves comparable or better accuracy. What are the specific rule counts for FIGS-BD versus XGBoost on each dataset, and how does the single multi-output model architecture of FIGS-BD compare in parameter count to the per-class XGBoost ensemble?
Unresolved.
Planning triage (not verified knowledge): {}
Answer facts: —
Verified negative-search sections: S009
All catalogued substantive sections searched unsuccessfully: False

### Q0017 — partial
The ATTI ranking algorithm (Algorithm 1) is referenced with details deferred to Appendix A.2. What is the precise mathematical formulation of the variance-based ranking, including how the 'variance of absolute predictions across the target dimension' is computed along the tree path for a given sample?
The supplied sections do not contain the precise mathematical formulation. The main text (line 92) states the ranking is based on 'the highest variance of absolute predictions (across the target dimension) path, from where the concepts are identified, that the sample falls down,' and defers full details to Algorithm 1 and Appendix A.2. For the linear CTT case, the ranking is based on 'the highest variation of absolute values of the product of fitted coefficients and predicted concept values.' The authors interpret higher variance as representing 'volatile' contributions most important to intervene on. The exact computation (e.g., whether variance is over the set of target-dimension outputs at each node, or over the sequence of predictions along the path, and how the path is defined) is not recoverable from the supplied text.
Planning triage (not verified knowledge): {}
Answer facts: F00024, F00025
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0018 — open
In the CEBaB case study, FIGS ATTI identified three concepts ('Customer Expectations', 'Overall Satisfaction', 'Service Quality') as the most critical for intervention, yet only one intervention was required to correct the prediction. What specific intervention was applied, and why was a single intervention sufficient when three concepts were flagged as critical?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0019 — partial
The text attributes FIGS-BD's superior intervention performance to 'the impact of editing with binary values (rather than with predicted training data quantiles).' What is the mechanistic or mathematical reason why binary concept editing produces more effective intervention rankings than continuous (logit-based) editing, and is this advantage consistent across all concept types or specific to certain interaction structures?
The evidence does not isolate the binary-editing mechanism from the FIGS tree architecture. The ablation (F00027) compares 'CBM FIGS + FIGS ATTI' vs 'CBM Linear + Linear ATTI', conflating model structure and editing strategy. No ablation varies only the editing type (binary vs continuous) while holding the model fixed. The consistent Linear < Random pattern across all four datasets (F00026, F00031) suggests that the model's ability to identify relevant concepts (i.e., the tree structure capturing interactions per F00034) is the primary driver of intervention quality, since even uninformed Random selection outperforms Linear ATTI's informed-but-incorrect recommendations. This indirectly argues that architecture, not editing type, is the dominant factor, but the binary-vs-continuous question remains formally unresolved. Whether the advantage is specific to higher-order interaction structures (where binary values create sharper decision boundaries) is not tested.
Planning triage (not verified knowledge): {}
Answer facts: F00026, F00027, F00031, F00034
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0020 — answered
The claim that FIGS-BD on TravelingBirds 'potentially further disentangles the detrimental spurious correlation that was propagated into the original linear CTT model' is hedged with 'potentially.' What specific analysis or evidence (e.g., correlation structure comparison, concept-target weight inspection) supports or refutes the interpretation that the accuracy gain is due to spurious correlation removal rather than simply better concept ranking?
The paper provides no specific analysis or evidence that supports or refutes the spurious-correlation interpretation. The claim at L96 is explicitly hedged with 'potentially' and is appended after the authors' own stated explanation (binary-value editing + FIGS ATTI effectiveness). No correlation-structure comparison, no inspection of which concept-target weights are spurious, and no ablation that isolates the disentanglement effect from the ranking effect is present in the supplied sections. The interpretation remains a speculative hypothesis with no supporting evidence in the paper.
Planning triage (not verified knowledge): {}
Answer facts: F00028, F00029
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0021 — open
The future work mentions 'counterfactual predictions with FIGS' rather than 'FIGS-BD'. What is the relationship between FIGS and FIGS-BD in the context of counterfactual prediction, and does the binary-augmented distillation step play a role in generating counterfactuals?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0022 — open
What specific challenges would arise when extending the FIGS-BD binary-augmented distillation approach to post-hoc CBMs, where concepts are learned independently of the model's training process?
Unresolved.
Planning triage (not verified knowledge): {'decision': 'defer', 'round': 2}
Answer facts: —
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

### Q0023 — partial
How does the choice of binarization threshold (fixed >0 vs data-driven) affect the approximation quality of the FIGS-BD student and the effectiveness of adaptive test-time intervention? Specifically: (a) is the student's fidelity sensitive to the specific threshold value, and is >0 optimal across all four datasets or dataset-specific? (b) how do the two strategies compare, particularly when concept predictions are noisy or miscalibrated?
The paper does not provide any experimental comparison, ablation, or justification for the choice of binarization threshold. (a) It is unclear which threshold was used in the reported experiments; both are mentioned as options in the method description (L47) but the results section does not specify. (b) There is no discussion of sensitivity to the threshold value or of conditions under which one strategy might be preferable. (c) The paper does not acknowledge this as a design limitation or open question. The only substantive information available is that both strategies are presented as valid inputs to the FIGS-BD pipeline, with the >0 threshold motivated by interpretability (L47, L45) and the data-driven threshold motivated by minimizing distance to true concepts (L47).
Planning triage (not verified knowledge): {}
Answer facts: F00011, F00038, F00010
Verified negative-search sections: —
All catalogued substantive sections searched unsuccessfully: False

## Scoped assessments and repair history
### A00001 — not_found
The specific mapping function from the corrected binary concept values back to the original continuous concept representation is not described in the supplied sections. The text (referenced in F00005) states only that 'the corrected binary concept values are mapped back to the original concept representation for the CTT model' without specifying the functional form (e.g., identity mapping 0→0/1→1, inverse of the binarization threshold, or some other transformation). The relevant details may reside in the distillation section or Appendix, neither of which is included here.
Inspected sections: S010
Related facts: F00005
Questions: Q0003

### A00002 — not_found
No specific rule counts or model size numbers for FIGS-BD or XGBoost are provided in the supplied sections. The text only states FIGS-BD has 'significantly less rules' and uses a 'single multi-output model' versus XGBoost's per-class ensemble, without quantification.
Inspected sections: S009
Related facts: F00021
Questions: —

### A00003 — not_found
Specific rule counts for FIGS-BD and XGBoost on any dataset are not present in the supplied sections. The only structural information given is that XGBoost 'fits a separate model for each class' while FIGS-BD 'fits a single multi-output model,' and that FIGS-BD has 'significantly less rules.' No numerical rule counts or parameter counts are provided.
Inspected sections: S009
Related facts: F00021
Questions: Q0016

### A00004 — not_found
S007 (L43–L60) does not specify the mapping function from binary concept values back to the original continuous concept representation. The section describes only the forward direction (continuous → binary via thresholding at L47) and the distillation of the CTT CBM using binary concepts and teacher logits. No inverse mapping, reconstruction rule, or interpolation scheme is stated anywhere in the section.
Inspected sections: S007
Related facts: F00005, F00004
Questions: —

## Archived and disputed records
- F00044 [superseded] The finding that Linear ATTI underperforms Random ATTI is consistent across all four datasets (AGNews, CEBaB per F00031; CUB, TravelingBirds per F00026). On CUB/TravelingBirds, F00026 confirms Linear is worse than both FIGS and Random at all budgets (Random approaches FIGS at high budgets but Linear stays below both). However, F00031 does not specify budget-dependence for the Linear < Random comparison on AGNews/CEBaB, so full budget-robustness on those datasets is unestablished. (replacement: F00049)
- F00045 [superseded] F00026 establishes that Random selection 'eventually approaches or slightly exceeds FIGS at high intervention budgets' but provides no specific budget threshold at which the gap closes. The FIGS advantage over Random is therefore a low-budget efficiency gain (fewer interventions to reach a target accuracy), not a ceiling improvement. This substantially qualifies any claim of unconditional 'superiority' of FIGS ATTI over Random: at sufficiently large budgets, Random achieves equivalent or better outcomes. The practical significance depends on the intervention budget constraint, which the paper does not explicitly define as a decision criterion. (replacement: F00049)

## Original rejected candidates
- C00003 [partial] Current concept intervention work does not account for difficulties of interventions in high-pressure environments with practitioners lacking full domain experience, a scenario where machine learning could be most effectively utilized (e.g., medical diagnosis). — The source mentions medical diagnosis as a case where CBMs with practitioner intervention have potential, but does not explicitly label it as an example of the high-pressure scenario. The fact adds '(e.g., medical diagnosis)' as an illustration of the high-pressure scenario, which is a conflation of two separate statements.
- C00036 [partial] Figure 1 illustrates a scenario where the CBM incorrectly identifies 'long legs' in a bird image due to spurious correlations between water and long-legged birds like seagulls. FIGS ATTI recommends 2 concepts to intervene on, resulting in the correct prediction (Least Auklet instead of Pigeon Guillemot). — The source hedges with 'perhaps due to the spurious correlations between water and long legged birds like seagulls,' but the fact states the cause definitively without the 'perhaps' qualifier.
