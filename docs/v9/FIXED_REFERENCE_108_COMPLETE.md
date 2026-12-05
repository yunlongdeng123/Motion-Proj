# 固定外观参考C：补齐原108帧范围

任务 `WS-V9-FIXED-REFERENCE-108-COMPLETE-20261205`。用户恢复原raw000–099、raw112–119范围，共108帧。既有72帧池中仅49帧属于该范围，范围外23帧保留；本轮补raw041–099共59帧，完成后页面累计131帧。原108现场保持只读，新建独立现场，不重启原199或历史条件队列。

```mermaid
flowchart LR
  I[当前帧静态与车辆输入] --> Q[冻结 Qwen-Image-2.1]
  R[固定道路与车辆身份参考] --> Q
  Q --> P[透明提取与同帧注册]
  P --> C[原生可见贡献合成]
  C --> O[保留与移除A9的108帧回放]
  O --> E[同域评价与原生重放]
```

## 条件与精确复用

213次非旁路预测中，96次来自旧19帧和旧扩展，含raw041静态。准备阶段逐项核对最终提示词、两图顺序、模式与尺寸、模型revision、seed42、40步、CFG1与KV cache；原预测PNG保持字节不变。正式新调用117次、4680步。raw000对象为空，raw119沿用已认可整帧。

道路与身份参考均为既有raw119外观锚点，生成不读取QUERY实拍RGB。对象输入沿用原ROI或完整RGBA，raw058–099显式继承原raw057全画布处理策略；106个对象处理版本均按原记录SHA找到真实源码。raw056→057路线边界单列，不改成统一裁切，不按高度裁车底。

## 真实执行

约13分钟真实GPU smoke完成六次、240步：raw041、057、058各两层，前四次退出后由新进程恢复余下两次，覆盖保存、原生合成和CPU评价。另一次raw041对象新进程重放与smoke像素差0；raw041静态与旧预测差0，正式首调用与smoke对象也差0。smoke峰值19.738GiB，正式首调用19.797GiB。显存检查要求空闲至少23GiB，进程容量上限27GiB；不抢占其他任务。

正式生成按12次调用分批，完成每个成对结果即原子发布。增量观察器只取回已核验完整帧，主评价节点仍使用`S1_FIXED_REFERENCE19`稳定ID；其标题与available_frames按真实进度更新。raw119和范围外23帧不重算。

## 验收与复现入口

源码位于 `scripts/worldsim_fixed_reference_108_complete/`。远端部署时将`prepare.py`、`controller.py`、`audit_and_pack.py`复制到独立现场根目录，配套冻结`code/motion_proj/worldsim_v9/`和`code/docs/v9/QWEN_RECIPE.json`。`prepare.py`核对并链接旧输入；`controller.py`只执行当前协议；CPU `audit_and_pack.py`等待正式108帧、核对213次记录并重放432张合成。旧原始现场及模型依赖由资产索引定位，不覆盖旧文件。

本地`common.py`支持`WORLDSIM_WORKSPACE_ROOT`指定用户工作区。`observe.py`增量取回、更新原evaluation_ABC；`collect_native.py`取回评价N的432张PNG，车辆使用真实RGBA并从其alpha生成灰度图；本轮对照页与裁切图使用这些实际评分输入。`take_and_validate.py`等待远端证据就绪、逐文件验证原始包、在Windows复算C/N指标，再构建100帧/8帧各保留和移除A9的10Hz视频。`validate_pages.js`验证动态路径与持久化选择。

原始证据在生成期间由`prefetch.py`提前同步。`content_cache.py`按SHA复用本地既有原始资产，只把缺失文件分块传输，最多4条连接；每块和每个文件分别核验。远端原始包使用固定时间、排序和权限的ZIP_STORED，本地从同一清单独立组装并比较整包SHA；两端两文件46,104字节的真实协议smoke已字节一致。模型、输入和采样不受传输流程影响。

N为用户指定最佳原生S1：D＋影域修正，不是旧逐帧扩散A。固定道路域评价105个非锚相邻对，原始RGB、高频与轮廓分列；raw118→119认可锚点单列。调用账本分别记录117次正式、6次smoke及1次工程重放；新增训练、场景更新和PE调用均0。

执行阶段、最终结果与归档位置见[资产索引](FIXED_REFERENCE_108_COMPLETE_ASSETS.json)及[当前研究状态](../RESEARCH_STATUS.md)。完成结果取回、指标核对、发布与Git同步后，确认无其他任务才执行官方关机。human_verdict=null；failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=none。

免责声明：本轮补齐既有二维扩散基线的覆盖，先前高频时序与车辆部件形状负例继续保留；未证明隐藏几何、物理接地或跨场景一致性通过；离线DOM核验不代替Chrome布局验收。
