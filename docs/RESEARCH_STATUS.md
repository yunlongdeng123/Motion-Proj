# 当前研究状态

更新：2026-12-05（Asia/Singapore）。

用户要求补齐原固定外观参考C的108帧范围：raw000–099、raw112–119。[独立续作](v9/FIXED_REFERENCE_108_COMPLETE.md)已完成真实GPU预检，进入正式生成。旧108现场49个完整帧及raw041静态共96次预测已按逐调用条件精确核对后复用；剩59帧需要117次编辑。原72帧池中范围外23帧保留，完成后主evaluation_ABC累计131个真实C帧。

新现场为 `/root/autodl-tmp/_wsjob/S1_fixed_reference_108_complete_20261205`；旧108、已关闭199及历史条件控制器均未恢复。六次、240步GPU smoke覆盖ROI和完整RGBA输入、保存、进程续跑、原生合成和CPU评价；新增一次新进程重放与旧raw041静态均像素差0，正式raw041车辆入口也像素差0。smoke峰值19.738GiB，正式首调用19.797GiB。实际调用和完成帧读取现场status、progress和账本，不以此快照代替实时状态。

方法保持生产C：Qwen-Image-2.1固定revision，两张有序参考，冻结最终提示词，seed42、40步、CFG1、KV cache；新增训练、场景更新、PE调用均0。当前最佳扩散仍为用户指定C，最佳重建仍为S1：D＋影域修正。此前57帧低频色度和轮廓改善、高频时序退化及原始车辆形状负例继续有效；本轮是覆盖补齐，不宣称方法修复或历史条件胜出。

本轮N对照已改用实际评价PNG与真实RGBA；冻结输入和已完成预测在GPU生成期间按内容校验预取，原始包以双端确定性ZIP重建核验。后续依次完成108帧原生合成重放、Windows/Linux指标复算、真实连续视频、主页面核验、原始证据取回、双端发布和Git同步。全部交付且确认无其他任务后再执行用户授权关机；历史KEEP_ON回执保持原字节。资产与阶段见[索引](v9/FIXED_REFERENCE_108_COMPLETE_ASSETS.json)。

task=WS-V9-FIXED-REFERENCE-108-COMPLETE-20261205；human_verdict=null；problem_solved=false；failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=none。
