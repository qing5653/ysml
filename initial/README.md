# initial 归档说明

本目录保留立项前期和旧实验链路的材料，便于追溯和复现。它们不代表当前中期主线已经完成，也不能作为小型轴承目标上的性能结论。

- data/fa031-main：NEU-DET 原始数据及附带文件，仅用于历史参考。
- datasets/bearing_defect_distill：基于旧实验生成的蒸馏数据。
- experiments：NEU-DET 上的训练、验证、预测、剪枝和速度测试产物。
- models/weights：旧剪枝权重。
- docs/experiment_report.md：旧自动实验报告。
- docs/legacy_materials：旧 PPT/报告草稿、旧界面图片和不适用于当前分支的模板。
- models/yolo26n.pt：未接入当前 YOLO11 流程的备用权重。

根目录的历史配置已更新为从 initial/ 读取 NEU-DET，旧链路仍可追溯。中期主线应另行建立面向已量测小型轴承的数据配置，不应把 NEU-DET 指标写成轴承目标尺寸上的结论。
