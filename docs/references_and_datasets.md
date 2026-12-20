# 参考文献与可用数据集清单

本清单按任务类型整理。NEU-DET 和现有 YOLO11 实验仅作为前期可行性验证记录；后续研究应优先使用真正的轴承数据，并根据数据形态选择视觉检测、振动诊断或多模态路线。轴承振动数据集需要将模型输入改为时序信号、频谱图或时频图。

## 一、优先推荐的视觉检测数据集

| 数据集 | 任务与规模 | 标注形式 | 与当前项目的关系 | 来源 |
|---|---|---|---|---|
| NEU-DET | 约 1800 张灰度钢材表面图像，6 类缺陷 | 检测框 | 仅保留为前期可行性验证，不作为后续研究数据 | [本地说明](../data/fa031-main/README.md)；[数据集论文 DOI](https://doi.org/10.1016/j.apsusc.2013.09.002) |
| GC10-DET | 约 2300 张金属表面图像，10 类缺陷 | 检测框 | 可作为工业表面缺陷方法迁移数据，不代表轴承场景 | [GitHub 数据集索引](https://github.com/lwtzxd/GC10-DET-Metallic-Surface-Defect-Dataset) |
| Severstal Steel Defect | 约 12,568 张钢材图像，4 类缺陷 | 像素掩膜，可转检测框 | 适合做分割或由掩膜转换成 YOLO 框；数据量大 | [Kaggle 官方竞赛页](https://www.kaggle.com/c/severstal-steel-defect-detection) |
| DeepPCB | 约 1500 对 PCB 模板/缺陷图像，6 类缺陷 | 检测框 | 适合验证小目标和多类别工业缺陷检测 | [官方 GitHub](https://github.com/tangsanli5201/DeepPCB) |
| Magnetic Tile Defect | 约 1300 张磁瓦图像，5 类典型缺陷 | 分类/检测标注，需核对版本 | 适合检验纹理缺陷和弱对比缺陷 | [GitHub 数据集索引](https://github.com/abin24/Magnetic-tile-defect-datasets) |
| KolektorSDD / KSDD2 | 工业表面缺陷图像，缺陷比例低 | 像素掩膜 | 适合研究少样本、类别极不平衡和异常检测 | [VICOS 数据集页](https://www.vicos.si/Resources/KolektorSDD) |
| MVTec AD | 5354 张高分辨率图像，15 个工业对象 | 像素级异常掩膜 | 适合异常检测和跨产品泛化，不是标准 YOLO 检测框任务 | [MVTec 官方页面](https://www.mvtec.com/company/research/datasets/mvtec-ad) |
| MVTec LOCO AD | 3644 张图像，5 类对象 | 逻辑/结构异常标注 | 适合研究装配错误、缺件和结构异常 | [MVTec LOCO AD](https://www.mvtec.com/company/research/datasets/mvtec-loco) |
| BTAD | 约 2500 张真实工业图像，3 类产品 | 异常掩膜 | 适合做少样本异常检测对比 | [官方 GitHub](https://github.com/pankajmishra000/BTAD) |
| DAGM 2007 | 10 类纹理缺陷，合成工业纹理 | 像素掩膜 | 适合验证纹理增强和候选区域算法 | [DAGM 数据集说明](https://hci.iwr.uni-heidelberg.de/content/weakly-supervised-learning-industrial-optical-inspection) |

### 新路线中的视觉数据优先级

1. **真实轴承表面图像**：优先级最高；需要确认来源、授权、类别和边界框标注质量。
2. **GC10-DET**：仅作为工业表面缺陷预训练或方法迁移验证，不作为轴承结论的主要证据。
3. **DeepPCB**：目标小、类别多，适合做通用小目标检测方法迁移验证。
4. **Magnetic Tile Defect**：纹理缺陷明显，适合做候选区域和弱纹理增强的补充实验。
5. **Severstal**：如果研究分割或掩膜转框，可作为扩展数据集；不应替代轴承数据。
6. **MVTec AD/KolektorSDD2**：适合异常检测，不建议直接与 YOLO 检测 mAP 混合比较。

## 二、轴承专用数据集

这些数据集主要采集振动、电流、转速和退化过程信号，不是表面照片。它们适合 1D-CNN、TCN、LSTM、Transformer 或“时频图 + 2D 检测/分类网络”研究。

| 数据集 | 主要内容 | 适合研究的问题 | 来源 |
|---|---|---|---|
| CWRU Bearing Data Center | 正常、内圈、外圈、滚动体故障；多负载、多采样率振动信号 | 轴承故障分类、域变化、基准模型 | [Case Western Reserve University](https://engineering.case.edu/bearingdatacenter) |
| Paderborn University Bearing Dataset | 人工损伤和真实损伤轴承，多工况振动/电流信号 | 少样本、跨工况、真实/人工损伤差异 | [Paderborn Bearing Data Center](https://mb.uni-paderborn.de/en/kat/research/independent-research-groups/kugellager/bearing-datacenter) |
| XJTU-SY Bearing Dataset | 15 个轴承的全寿命退化数据，3 种工况 | 剩余寿命预测、退化建模、早期故障预警 | [XJTU-SY 数据集主页](https://biaowang.tech/xjtu-sy-bearing-datasets/) |
| IMS Bearing Dataset | 轴承从正常运行到失效的长时间序列 | 全寿命预测、退化趋势和预警 | [NASA Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) |
| FEMTO-ST / PRONOSTIA | 加速退化试验，多个载荷和转速工况 | RUL 预测、跨工况泛化 | [FEMTO-ST PHM 页面](https://www.femto-st.fr/en/Research-departments/AS2M/Research-groups/PHM) |
| MFPT Bearing Fault Dataset | 正常、内圈、外圈故障，多种负载条件 | 故障诊断和信号特征提取 | [MFPT 官方数据页](https://mfpt.org/fault-data-sets/) |

### 轴承图像数据的现实情况

公开、规模足够、带精确缺陷框的“轴承表面照片”数据集明显少于钢材、PCB 和通用工业异常数据集。项目中提到的 Bearing12、实验室自采图像等，应在论文中明确给出数据来源、授权方式、样本数量、缺陷类别、标注格式和训练/验证划分；在这些信息补齐前，不宜把 NEU-DET 作为轴承图像数据集描述。

## 三、建议优先阅读的参考文献

### 检测、特征与小目标

1. Achanta, R. et al. **SLIC Superpixels Compared to State-of-the-Art Superpixel Methods**. IEEE TPAMI, 2012. [DOI](https://doi.org/10.1109/TPAMI.2012.120)
2. Haralick, R. M. et al. **Textural Features for Image Classification**. IEEE TSMC, 1973. [DOI](https://doi.org/10.1109/TSMC.1973.4309314)
3. Lin, T.-Y. et al. **Focal Loss for Dense Object Detection**. ICCV, 2017. [DOI](https://doi.org/10.1109/ICCV.2017.324)
4. Tan, M. et al. **EfficientDet: Scalable and Efficient Object Detection**. CVPR, 2020. [DOI](https://doi.org/10.1109/CVPR42600.2020.01079)
5. Wang, C.-Y. et al. **YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors**. arXiv:2207.02696, 2022. [arXiv](https://arxiv.org/abs/2207.02696)
6. Wang, A. et al. **YOLOv10: Real-Time End-to-End Object Detection**. arXiv:2405.14458, 2024. [arXiv](https://arxiv.org/abs/2405.14458)

### 蒸馏、剪枝与部署

7. Hinton, G. et al. **Distilling the Knowledge in a Neural Network**. arXiv:1503.02531, 2015. [arXiv](https://arxiv.org/abs/1503.02531)
8. Han, S. et al. **Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding**. ICLR, 2016. [arXiv](https://arxiv.org/abs/1510.00149)
9. Li, H. et al. **Pruning Filters for Efficient ConvNets**. ICLR, 2017. [arXiv](https://arxiv.org/abs/1608.08710)
10. He, Y. et al. **Channel Pruning for Accelerating Very Deep Neural Networks**. ICCV, 2017. [DOI](https://doi.org/10.1109/ICCV.2017.155)
11. Liu, Z. et al. **Learning Efficient Convolutional Networks through Network Slimming**. ICCV, 2017. [DOI](https://doi.org/10.1109/ICCV.2017.298)

### 工业缺陷与异常检测

12. Bergmann, P. et al. **MVTec AD—A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection**. CVPR, 2019. [DOI](https://doi.org/10.1109/CVPR.2019.00982)
13. Bergmann, P. et al. **The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection**. IJCV, 2021. [DOI](https://doi.org/10.1007/s11263-020-01400-4)
14. Tabernik, D. et al. **Segmentation-Based Deep-Learning Approach for Surface-Defect Detection**. Journal of Intelligent Manufacturing, 2020. [DOI](https://doi.org/10.1007/s10845-019-01476-x)
15. Smith, W. A., Randall, R. B. **Rolling Element Bearing Diagnostics Using the Case Western Reserve University Data: A Benchmark Study**. MSSP, 2015. [DOI](https://doi.org/10.1016/j.ymssp.2015.04.021)
16. Nectoux, P. et al. **PRONOSTIA: An Experimental Platform for Bearings Accelerated Degradation Tests**. IEEE PHM, 2012. [Google Scholar 检索入口](https://scholar.google.com/scholar?q=PRONOSTIA+An+Experimental+Platform+for+Bearings+Accelerated+Degradation+Tests)

## 四、对本项目的落地建议

建议先建立两个清晰的实验分支：

- **视觉缺陷检测分支**：真实轴承表面图像为主；GC10-DET/DeepPCB/Magnetic Tile 仅用于通用工业视觉方法迁移，统一成 YOLO 标注格式后比较 mAP50、mAP50-95、Recall、FPS 和跨数据集性能。
- **轴承故障诊断分支**：CWRU + Paderborn，先用 1D-CNN 或时频图模型完成故障分类，再决定是否与表面视觉检测系统合并。

当前最稳妥的后续路线是：先确定真实轴承数据形态，再决定视觉检测或振动诊断主线。NEU-DET 只在项目历史中作为可行性验证，不再作为后续论文的主要实验依据。若暂时拿不到轴承表面图像，可先用 CWRU/Paderborn 完成轴承振动故障诊断主线，同时把工业视觉数据集作为独立的方法迁移实验。
