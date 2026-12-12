# 当前研究状态

更新：2026-12-12T09:44:55+08:00（Asia/Singapore）。

当前阶段：scene-065 三摄原机位199时刻的ReCam视频处理及前视固定参考分层删A9；当前快照活动任务为无活动工作器（以快照为准）。用户指定发布分支为 `research/worldsim-v9-layered-diffusion-editing`。

本轮复用车辆框筛选版分层高斯场（S1）35K，权重SHA `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。raw000–198、10Hz、三摄原机位0米；ReCam两个121帧窗口覆盖0–120与78–198，以raw98/99固定切点取199帧。前视删A9使用原C固定外观参考的静态层与A20车辆层合成，再进入同机位ReCam；左右前视删车待开展。

本机已通过图片清单与解码核验：原生完整画幅597/597，ReCam同视场原生条件597/597，三摄ReCam新输出597/597；前视原生删除199/199、Qwen合成199/199、最终ReCam199/199。逐帧入口与组件图见 [本轮报告](../deliverables/research/S1_front3_recam199_20261211/index.html)、[A/B/C工作台入口](../deliverables/editable_abc_20261128/evaluation_ABC/index.html#s1-recam199)。

执行状态与图片数量分别记录：

- `qwen_layers`：`complete`。
- `recam_smoke`：`complete`。
- `qwen_smoke`：`complete`。
- `qwen_layers_full`：`complete`。
- `recam_keep_front`：`complete`。
- `recam_keep_left`：`complete`。
- `recam_keep_right`：`complete`。
- `qwen_all`：`complete`。
- `recam_edit_front`：`complete`。

四条正式视频均为199帧、10Hz，已完成独立解码及每摄43帧重叠检查。正前视Qwen的398张模型输入由35K原生图层逐像素复算，398次双层调用及199帧合成的来源核验通过。 实例保持开机，模型与原始实验数据保存在远端。

历史新视角结果继续见 [2026-12-09汇总](v9/LATEST_RESULTS.md)。本轮与既有前视右移1米／121帧试验单列，未新增场景训练。

task/run=`S1_front3_recam199_20261211`；human_verdict=null；failure_ledger_delta=none。

免责声明　原机位0米未列入ReCam公开的离散训练偏移。相机间一致性及三维、闭环效果仍待科学验收。
