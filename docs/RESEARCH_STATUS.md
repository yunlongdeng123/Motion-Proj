# 当前研究状态

2026-12-09 · OmniRe-noSMPL官方扩展40K训练、固定横移与连续路径完成。

任务`OMNIRE-FINAL40K-20261209`。40K完整检查点及本地无损恢复通过，378测试视图、398连续帧、18拟合图完成。5K至25K改善明显；25K至40K原机位继续提升，但横移收益不一致，raw119正向局部回退保留。两帧道路支撑的11个偏移中8个汇总P90下降，±1米侧缘拖影及±2米碎裂仍明显，未宣布新视角科学验收通过。

同机位198个横移图与5K、25K、历史S1和HUGSIM可交互比较，Chrome三宽和同步视频通过。原位相机与新机位分开，22组稀疏深度CPU复核差0、66组浮点RGB重组差0。官方trainer配置逐字段一致，仅noSMPL与场景/预加载/保存策略差异单列。原S1与固定参考扩散保持原版。

[执行与组件图](../research/omnire_final40k_20261209/README.md) · [配置差异](autoresearch/omnire_final40k_20261209/configuration_alignment.json) · [CPU验证](autoresearch/omnire_final40k_20261209/cpu_verification.json)。原恢复段的4343次重放单列，不增加正式方法日历。GPU保持开机，电源动作0；不恢复旧控制器、不自动追加训练。failure_ledger_delta:none；human_verdict:null。
