# Adaptive Test-Time Intervention for Concept Bottleneck Models

**Matthew Shen\*, Aliyah R. Hsu\*, Abhineet Agarwal, and Bin Yu**  
Matthew Shen — Department of Statistics, Columbia University (ms7079@columbia.edu)  
Aliyah R. Hsu — Department of EECS, UC Berkeley (aliyahhsu@berkeley.edu)  
Abhineet Agarwal — Department of Statistics, UC Berkeley (aa3797@berkeley.edu)  
Bin Yu — Department of Statistics, EECS, Center for Computational Biology, UC Berkeley

\* Equal contribution.

Published at Building Trust Workshop at ICLR 2025  
arXiv:2503.06730v2 [cs.LG], 14 Apr 2025

## Abstract

Concept bottleneck models (CBM) aim to improve model interpretability by predicting human level “concepts” in a bottleneck within a deep learning model architecture. However, how the predicted concepts are used in predicting the target still either remains black-box or is simplified to maintain interpretability at the cost of prediction performance. We propose to use Fast Interpretable Greedy Sum-Trees (FIGS) to obtain Binary Distillation (BD). This new method, called FIGS-BD, distills a binary-augmented concept-to-target portion of the CBM into an interpretable tree-based model, while maintaining the competitive prediction performance of the CBM teacher. FIGS-BD can be used in downstream tasks to explain and decompose CBM predictions into interpretable binary-concept-interaction attributions and guide adaptive test-time intervention. Across 4 datasets, we demonstrate that our adaptive test-time intervention identifies key concepts that significantly improve performance for realistic human-in-the-loop settings that only allow for limited concept interventions. All code is made available on Github.

Code: https://github.com/mattyshen/adaptiveTTI

## 1. Introduction

Deep learning (DL) has achieved impressive performance in various domains such as computer vision (CV) and natural language processing (NLP). Despite their success, DL models are often uninterpretable. Concept bottleneck models (CBMs) (Koh et al., 2020) aim to improve the interpretability of DL models by explaining predictions in terms of human-understandable “concepts”. CBMs can functionally be decomposed into two models: an input-to-concept model and a concept-to-target (CTT) model. Prior CBM work typically uses a linear CTT model for interpretability (Koh et al., 2020; Wong et al., 2021; Ludan et al., 2024). This limits the expressivity of the overall CBM, hurting downstream performance which instead requires CTT models that can capture more complex relationships between concepts. CBMs, especially with practitioner intervention (i.e., check correctness and edit prediction if necessary), have the potential to improve the trustworthiness and usability of models for cases like medical diagnosis (Oikarinen et al., 2023; Yuksekgonul et al., 2023). However, current concept intervention work does not account for difficulties of interventions in high pressure environments with practitioners lacking full domain experience: a surprisingly common scenario where machine learning could be most effectively utilized.

In this work, we address the lack of CTT model interpretability in all concept settings, especially when using complex models to capture complicated CTT relationships (i.e. NLP). We propose the distillation of the CTT portion of the CBM (CTT CBM) with an interpretable Fast Greedy Sum-Trees (FIGS) model (?). This allows human practitioners to understand the predictions made by the CTT CBM through a sum of contributions depending on interactions of concepts. The FIGS model, through its construction, also adaptively proposes and ranks concepts that are of highest priority for a practitioner to intervene on. The proposed distillation and adaptive test-time intervention process is visualized in Figure 1.

**Figure 1.** The CBM incorrectly identifies “long legs” in the image, perhaps due to the spurious correlations between water and long legged birds like seagulls. FIGS adaptive test-time intervention (ATTI) recommends a small number (2) of concepts based on a binarization of predicted concepts (including “long legs”) to intervene on, which results in the correct prediction.

The figure illustrates two stages:

1. **Distillation:** An input image $x$ is passed through the input-to-concept (ITC) and concept-to-target (CTT) portions of the teacher CBM. The original concept predictions are binarized using a threshold of $>0$. The FIGS-BD student is distilled using the binary concepts and the teacher's target outputs. In the illustrated example, the original CBM incorrectly predicts Pigeon Guillemot.
2. **Adaptive test-time intervention:** The FIGS-BD student ranks concept interactions for the particular sample. The highest-ranked interaction contains “all purpose beak” and “long legs”. The practitioner intervenes on these two concepts, and the corrected binary concept values are mapped back to the original concept representation for the CTT model. The model then correctly predicts Least Auklet.

## 2. Related Work

### 2.1 Concept Models

To improve model interpretability, models can be bottlenecked on human-level “concepts,” popularized by Koh et al. (2020). The usage of concepts to understand models has expanded to analyzing models post-hoc (Yuksekgonul et al., 2023), using other models (i.e. LLMs) or adapting models to iteratively generate and refine concepts for tasks (Oikarinen et al., 2023; Schrodi et al., 2024; Chen et al., 2019; Li et al., 2024; Ludan et al., 2024). Some concept models further learn soft rules (Vemuri et al., 2024) or (decision tree) structures (Nauta et al., 2021), using the predicted concepts to improve interpretability and practitioner usage. Xu et al. (2024) propose energy based CBMs to address limitations of CBMs in capturing nonlinear interactions, and similarly recognize the lack of a principled approach to test-time intervention.

### 2.2 Knowledge and Model Distillation

In knowledge and model distillation, introduced by Hinton et al. (2015), a compact student model is trained on the predictions of a larger, more complex teacher model to improve inference speed, computation, or even interpretability, while maintaining competitive predictive performance (Jiao et al., 2020). Having an interpretable model that mimics a complex model through distillation can increase the trustworthiness of complex models, streamlining their use into real-life environments.

## 3. FIGS Binary Distillation – FIGS-BD

We utilize the Fast Interpretable Greedy Sum-Trees (FIGS) algorithm (?) to distill the CTT CBMs. We modify the original FIGS algorithm by restricting the maximum depth of the trees learned to maintain interpretability and introduce a multi-output variant to distill the soft-labels (i.e. target logits or probabilities) of CTT CBMs. The FIGS composition of a flexible, yet upper bounded, number of trees and “rules” is inherently interpretable, and practitioners can thus understand predictions made by the (CTT) CBM (and the FIGS student model) as a sum of interactions between concepts.

In traditional CBMs, predicted concepts are often logits, which are highly uninterpretable and bring about unnecessary uncertainty to practitioners. An “on” or “off” binary representation of concepts alleviates this uncertainty and lack of interpretability. Thus, we binarize CBM predicted concepts with data-driven (minimize distance between true concepts) or interpretable ($>0$) thresholds, and distill the CTT CBM using these binary concepts, (teacher) predicted target logits, and FIGS, which we call FIGS-BD.

**Figure 2.** Effectiveness of adaptive test-time interventions for different concept-to-target models. Note the $x$-axis enumerates the number of *interactions* (of at most 3 concepts) intervened on.

The figure contains two test accuracy plots for CUB and TravelingBirds. The horizontal axis is the number of interactions intervened on (0–30), and the vertical axis is test accuracy (%). It compares two configurations: CBM FIGS + FIGS ATTI and CBM Linear + Linear ATTI. The FIGS configuration begins with lower accuracy, but surpasses the linear configuration after a small number of interventions and achieves substantially higher accuracy as interventions accumulate.

**Why FIGS?** Predicting targets from binary concepts constitutes learning a Boolean function

$$
f:\{0,1\}^{d}\rightarrow\mathbb{R}.
$$

All Boolean functions can be expressed as Fourier series (Spiro, 2016). Learning this Fourier series exactly requires exponential samples and time; FIGS-BD instead greedily approximates $f$ by constructing a sum of shallow trees.

## 4. Datasets and Teacher Models

Our experiments contain two tasks: CV and NLP. For CV, we train CBMs (Koh et al., 2020) on the Caltech-UCSD Birds-200-2011 (CUB) dataset (Wah et al., 2011) and the TravelingBirds (Koh et al., 2020) dataset, which is a variant of CUB where the image backgrounds associated with each bird class are changed from train to test time. CUB and TravelingBirds both pose as challenging prediction tasks with a high number of classes, while TravelingBirds also showcases a distribution shift from train to test time. For NLP, we train LLM-based Text Bottleneck Models (TBMs) (Ludan et al., 2024) on the AGNews topic classification dataset (Zhang et al., 2015) and the CEBaB restaurant reviews (Abraham et al., 2022) dataset (regression task). These two datasets are deemed to have complicated concept interactions in nature that could not be captured in previous TBM work with a linear CTT model (Ludan et al., 2024). More details of experiments are in Appendix A.1.

*Following the definition in Section 1, a TBM is also a CBM. However, the models used in the NLP tasks are referred to as TBMs in the following sections to differentiate them from the CBMs used in the CV tasks.*

## 5. Distillation and Prediction Performance

Table 1 displays the best test performing CBM/TBM models (with CTT model specified), as well as FIGS and XGBoost (Chen & Guestrin, 2016) student models’ test prediction performance on the CUB, TravelingBirds, AGNews, and CEBaB datasets. A complete table, with other comparative baselines (decision tree and random forest), is in Appendix A.3. Depending on the dataset, the relationship between concept and target can either be very simple or very complex. CUB and TravelingBirds have a fairly linear CTT relationship. For AGNews and CEBaB, complex Transformer models capture the CTT relationship the best, necessitating distillation to improve interpretability and prediction understanding. As evident in the small difference between teacher and student model prediction performance, FIGS-BD is distilling effectively, even in out-of-sample data. FIGS-BD achieves over 92.5% of the performance of its teacher CBM on the test sets of all surveyed datasets, while generalizing better than the original CBM in some cases (CEBaB). FIGS-BD performs closely with XGBoost in the CUB and CEBaB datasets, and even outperforms XGBoost in the AGNews and TravelingBirds datasets despite being smaller (significantly less rules) and more interpretable (XGBoost fits a separate model for each class, while FIGS-BD fits a single multi-output model).

**Table 1. Best CBM/TBM test prediction performance with FIGS-BD and XGBoost student models across the 4 datasets.** “Teacher Pred” and “Student Pred” denote teacher and student test prediction performance, respectively.

| Dataset | Teacher | Student | Teacher Pred | Student Pred |
|:--|:--|:--|--:|--:|
| CUB (Acc %) | CBM Linear | FIGS-BD | 79.8 | 75.9 |
| CUB (Acc %) | – | XGBoost | – | 75.9 |
| TravelingBirds (Acc %) | CBM Linear | FIGS-BD | 51.8 | 47.9 |
| TravelingBirds (Acc %) | – | XGBoost | – | 47.7 |
| AGNews (Acc %) | TBM Transformer | FIGS-BD | 89.6 | 88.8 |
| AGNews (Acc %) | – | XGBoost | – | 88.0 |
| CEBaB (R-squared) | TBM Transformer | FIGS-BD | 0.868 | 0.871 |
| CEBaB (R-squared) | – | XGBoost | – | 0.877 |

## 6. Adaptive Test-Time Intervention Using FIGS-BD

**Figure 3.** Performance of CBM linear with adaptive test-time interventions for concepts suggested by different CTT models. FIGS ATTI greatly out-performs Linear ATTI.

The figure shows two test accuracy plots (CUB and TravelingBirds), comparing FIGS, Linear, and Random adaptive TTI strategies on the same linear CBM. The horizontal axis is the number of interactions intervened on (0–30), and the vertical axis is test accuracy (%). FIGS yields faster accuracy improvements than the other strategies at low intervention budgets. Random selection eventually approaches or slightly exceeds FIGS at high intervention budgets, whereas Linear ATTI performs worse than both.

In high-stakes environments (e.g., emergency rooms), practitioners cannot intervene across all concepts but rather can only do so for a limited number of concepts. In such scenarios, identifying an important ranking of concepts is crucial for accurate prediction. In this subsection, we consider the task: *adaptive test-time intervention (ATTI)* in which a human is allowed to intervene on a small number of concepts for a given test-example. We show how FIGS-BD can be used to adaptively rank the most important concepts for a human to validate before prediction.

We propose constructing a sample-specific ranking of concepts based on the highest variance of absolute predictions (across the target dimension) path, from where the concepts are identified, that the sample falls down. Algorithm 1 describes this process in pseudo code. Similarly, for linear CTT portions, we propose ranking concepts based on the highest variation of absolute values of the product of fitted coefficients and predicted concept values. We believe that higher variance (across the target dimension) represents “volatile” contributions that are the most important to intervene on. More details can be found in Appendix A.2.

**Quantitative prediction improvement on CUB and TravelingBirds.** We conduct an experiment where a practitioner is allowed to intervene on the top-$k$ interactions of concepts for a test sample recommended by various TTI methods. We consider top concepts recommended by FIGS-BD, a linear CTT, as well as random selection. We plot the results in Figure 3. FIGS identifies concepts that are much more relevant for making a correct prediction, indicating its utility in identifying relevant concepts for humans to validate.

Additionally, we conduct an ablation study comparing the original linear CTT model (CBM Linear) with linear ATTIs and the FIGS-BD CTT model (CBM FIGS) with FIGS ATTIs. We plot the results in Figure 2. The FIGS-BD CTT model quickly surpasses the linear with a practitioner’s interventions, reaching drastically higher test accuracy %s with a moderate to large number of interventions. Specifically, in as few as 3 and 1 interaction interventions for CUB and TravelingBirds, respectively, the FIGS-BD CTTs outperform linear CTTs. This highlights the impact of editing with binary values (rather than with predicted training data quantiles) and the effectiveness of FIGS ATTI. On TravelingBirds, FIGS-BD requires far less interventions (7) to reach the same accuracy as the maximum intervened on (30) linear model, potentially further disentangling the detrimental spurious correlation that was propagated into the original linear CTT model.

**Figure 4.** Left: number of uncorrectable samples of each intervention method. Right: count of iterations of intervention needed of each method to flip a wrong prediction into a correct one.

The left panel reports the following counts for the combined AGNews and CEBaB experiment:

| Adaptive TTI strategy | Uncorrectable samples |
|:--|--:|
| FIGS | 3 |
| Linear | 4 |
| Random | 4 |

Three uncorrectable samples are shared by all methods. The right panel presents violin plots of the number of intervention iterations needed for successful corrections, showing that FIGS tends to correct predictions in fewer iterations than the other strategies.

**Effectiveness for correcting model prediction on AGNews and CEBaB.** Unlike CUB and TravelingBirds, AGNews and CEBaB lack human-labeled concepts. To address this, we manually annotate a small set of misclassified samples from these datasets with concept labels. We then evaluate different intervention methods by measuring how many iterations of interventions it takes to “flip” an incorrect prediction to a correct one, intervening sequentially via ATTI interactions rankings.

Figure 4 shows results on AGNews and CEBaB (combined) using the linear CTT model with various ATTI strategies. FIGS ATTI consistently achieves successful flips with fewer iterations compared to other ATTIs. Moreover, it results in fewer uncorrectable samples (i.e., samples for which all recommended interventions fail to correct the prediction), and its uncorrectable samples are a strict subset of those from other methods, indicating that it successfully recovers some cases others cannot. In contrast, linear ATTI even underperforms random ATTI, suggesting that linear models struggle to recommend reliable concepts for intervention.

As a case study, we highlight an example from CEBaB where FIGS ATTI was the only method able to correct the model’s incorrect prediction, requiring just one intervention. The linear CTT model initially misclassified the review “My dining experience was one of the best. The food and service was outstanding. Everyone was very friendly just could have turned down the volume of the music a little.” with a rating of 5 instead of the ground-truth rating of 4. The model overemphasized the concept “Customer Expectations”, which was not present in the review. FIGS ATTI correctly identified “Customer Expectations”, “Overall Satisfaction”, and “Service Quality” as the most critical concepts for intervention, enabling a human to downweight the erroneous concept and produce the correct rating. In contrast, the other methods failed to surface this issue in their recommended interactions. In short, FIGS-BD ATTI’s superior performance results from its ability to identify concept interactions that are crucial in determining between two competing classes effectively for human intervention.

*Annotations were performed by three PhD students specializing in statistics or computer science.*

## 7. Conclusion

In this paper, we propose FIGS-BD: an algorithm to distill binary-augmented concept-to-target portions of CBMs to interpret their predictions as contributions of concept interactions. From the FIGS-BD student model, we introduce adaptive test-time intervention, which requires CBMs to propose a small number of concepts to be validated before prediction. FIGS-BD identifies more relevant concepts for accurate prediction. Future work involves extension to post-hoc CBMs, further empirical evaluation, and counterfactual predictions with FIGS.

## Acknowledgements

We gratefully acknowledge partial support from NSF grants DMS-2209975 and DMS-2413265, NSF grant 2023505 on Collaborative Research: Foundations of Data Science Institute (FODSI), the NSF and the Simons Foundation for the Collaboration on the Theoretical Foundations of Deep Learning through awards DMS-2031883 and 814639, NSF grant MC2378 to the Institute for Artificial CyberThreat Intelligence and OperatioN (ACTION), NIH grant R01GM152718 (DMS/NIGMS), a Berkeley Deep Drive (BDD) Grant from BAIR and a Dean’s fund from CoE, at UC Berkeley.
