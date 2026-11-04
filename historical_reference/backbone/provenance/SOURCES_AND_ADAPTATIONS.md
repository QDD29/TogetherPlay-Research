# 实现来源与适配边界

## 主要参考
- LightGCN: He et al., SIGIR 2020. Author repository https://github.com/gusye1234/LightGCN-PyTorch . Fixed symmetric normalized bipartite propagation, average ego plus propagated layers.
- XSimGCL: Yu et al., TKDE 2023 (arXiv:2209.02544). https://github.com/Coder-Yu/SELFRec/blob/5b0229423cb1c727e85a704d63e460368c8b9dde/model/graph/XSimGCL.py . Used signed normalized uniform perturbations, average propagated layers (not ego), intermediate-layer/final cross-layer InfoNCE.
- DimCL: Zhang et al., KDD 2025. https://github.com/zc-97/DimCL/blob/9dfae8d74e6d6f9b5dbdcd1670476f9cfd651ff6/model/graph/DimCL.py . Config https://github.com/zc-97/DimCL/blob/9dfae8d74e6d6f9b5dbdcd1670476f9cfd651ff6/conf/DimCL.conf . Compared this LightGCN+DimCL implementation, not DimXsimCL.
- Conditional generator: reused the prior user-supplied DMCIR-inspired PyTorch adaptation. Original Han & Chun 2025 DOI 10.3390/app15094784, https://github.com/JungkyuHan/DMCIR . GPL3 notices retained. No DMCIR+ refiner.

## 公平对照与有意适配
1. All teachers read only the same warm-item training graph, same dimensions (64), paired random negative streams, same total positive exposures per epoch, shared sampled raw-embedding squared L2, 30 epochs.
2. Large BPR minibatches (65536) allow full-data CPU comparison. Contrastive losses subsample at most512 unique users and512 unique positive items from each batch. This is NOT an exact original-paper training reproduction. Original public codes commonly use2048 minibatches.
3. Two graph layers for all graph variants, XSimGCL cross-layer index1, eps=.2, InfoNCE tau=.2. DimCL released config tau1=tau2=tau3=.001, fac=0. Its released eps is not consumed by noise generation, so no extra eps scaling was invented.
4. LightGCN averages ego and propagated layers; XSimGCL and DimCL average only propagated layers, following those public implementations. Therefore effects cannot be attributed solely to contrastive losses.
5. DimCL includes four trainable linear+GELU noise networks; intra-view gradient/coordinate factors and inter-view recommendation-gradient factor; straight-through Gumbel masks and second derivatives are retained. No dummy dimension dropout substituted.
6. Released DimCL fac1 allocates n*d*d arrays. Algebraic reduction preserves the literal public ones-minus-identity calculation; equality tested against a direct tensor implementation. We deliberately preserve the public generate_factors/denoise pairing rather than silently repairing it based on inferred intent.
7. Temporary backward calls used to inspect noise gradients were replaced by autograd.grad; temporary gradients in the original are zeroed before the actual update. Symmetric fixed CSR multiplication has an explicitly tested double backward. exp saturation is stabilized without changing the practical float32 sigmoid output.
8. Teacher hyperparameters chosen on warm validation seed17; cold generators chosen on cold validation; all selections freeze before any current-run test scoring. Old split already studied, so this remains exploratory follow-up.
9. Same previous item max-absolute-value scale and residual /2 transformation used for every teacher. A teacher can win warm recommendation but be harder to transfer. The study ranks the whole cold-start pipeline, not just warm recommendation.
10. Text features are previously trained warm-only TF-IDF/SVD caches. Same raw TF-IDF and128D content baselines use ONLY graph_train histories, not held-out warm validation/test positives.

## 审计与调试记录
The first attempted runs stopped at the first warm validation because this SciPy version returns sparse matrices for broadcast fancy indexing. common.py was corrected to densify only the small hit matrix (users x20). Both attempted training runs were restarted with unchanged protocol/seeds; no test outcomes had been scored. Failure logs remain in debug_logs/.

These are genuine trainable method adaptations, not a reproduction of paper benchmark rankings, exhaustive tuning, proof of convergence, or GPU memory measurements.

## 验证驱动的搜索补充（未看当前测试）
在第一次DimCL配置完成时，其30轮BPR约0.6907，接近随机初始化的0.693，不能据此断言模型上限差。保留原协议v1，并在v2为XSimGCL与DimCL各增加CL权重.001、学习率.003/.01两个配置。总计MF/LightGCN各2个，XSimGCL/DimCL各4个候选配置。所有选择仍只使用暖验证指标；未更改已有运行的网络、数据或损失，也未删除不利配置。部分早期运行记录携带v1哈希，后续携带v2；最终检查点按文件哈希冻结。此为自适应验证搜索，不是始终固定的等数量网格，也不是测试选参。
