"""Compact technical notes bound to actually retrieved fields."""
from pathlib import Path
import json
import numpy as np
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208')
def main():
    complete=(BASE/'results/40k/render_complete.json').exists();stage='40k' if complete else '5k'
    factual=[]
    for key in ['5k','25k','40k']:
        p=BASE/'results'/key/'factual_native.json'
        if not p.exists():continue
        rows=json.loads(p.read_text())['views']
        values=[np.mean([r['psnr_db'] for r in rows if r['camera']==i]) for i in range(3)]
        factual.append(f'<tr><td>{key.upper()}</td>'+''.join(f'<td>{x:.2f}</td>' for x in values)+'</tr>')
    findings='40K 训练进行中；以下为 5K 中途诊断。' if not complete else '40K 已完成；查看同位姿对照及下方分量。'
    stopped=BASE/'training_status.json'
    status=json.loads(stopped.read_text(encoding='utf-8')) if stopped.exists() else {}
    if status and not complete:findings=status['headline']
    review=BASE/'visual_review.json'
    if complete and review.exists():findings=json.loads(review.read_text(encoding='utf-8'))['headline']
    html=f'''<section><h2>当前观察</h2><p>{findings}</p>'''
    if stopped.exists():html+='<p><a href="audit20k/index.html">20K 黑斑核查与原生复现方案</a></p>'
    if not complete:
        html+='<p>横移 ±1m 时近车侧缘仍有碎裂。环境图学入了车辆纹理，横移后暴露出彩色条带；高斯 RGB 贡献中的亮条带明显减少。独立背景也存在车辆形状污染。</p>'
    elif review.exists():html+=''.join('<p>'+s+'</p>' for s in json.loads(review.read_text(encoding='utf-8'))['findings'])
    html+='<table><caption>18张官方训练机位 · 拟合图 PSNR / dB</caption><thead><tr><th>权重</th><th>前视</th><th>左前</th><th>右前</th></tr></thead><tbody>'+''.join(factual)+'</tbody></table><p class="muted">训练机位包含官方相机微调；上方新视角使用固定物理机位。PSNR 只度量这18张拟合图。</p></section>'
    html+='''<section><h2>HorizonForge 的修复阶段</h2><p>论文用偏移渲染、再次重建和回到原机位渲染来制造退化训练对，训练视频扩散修复高斯新视角伪影。其展示视频经过这一修复器；当前对照对应进入修复器前的三维渲染。</p><p><a href="file:///D:/Downloads/Wang_HorizonForge_Driving_Scene_CVPR_2026_supplemental%20(1)/43826_supp/43826_supp.pdf#page=5">用户材料 · 第5页</a> · <a href="https://arxiv.org/abs/2602.21333">HorizonForge 论文</a></p></section>'''
    if (BASE/'diagnostics'/stage/'depth_119.png').exists():
        html+=f'''<section><h2>深度与可见性</h2><a href="diagnostics/{stage}/depth_119.png"><img style="aspect-ratio:auto" src="diagnostics/{stage}/depth_119.png" alt="原机位与正负一米光学深度、深度中心离散度及A9可见贡献"></a><p class="muted">三行依次 −1m、原位、+1m。深度为期望光学 z；离散度为参与高斯中心沿光轴的标准差。</p><p><a href="diagnostics/{stage}/depth_194.png">另一时刻深度</a> · <a href="diagnostics/{stage}/119/gaussians_3d.html">A9 高斯中心、尺度与朝向</a> · <a href="diagnostics/{stage}/field_statistics.json">分量指标</a></p></section>'''
        html+=f'''<section><h2>天空与实例分量</h2><a href="diagnostics/{stage}/ownership_119.png"><img style="aspect-ratio:auto" src="diagnostics/{stage}/ownership_119.png" alt="天空本体、透明度、天空贡献及静动态分量"></a><p class="muted">上排：天空、几何不透明度、天空可见贡献。下排：完整图、背景可见贡献、A9可见贡献。</p></section>'''
    seq=BASE/'sequences/40k_native'
    if (seq/'sequence_complete.json').exists():
        html+='''<section><h2>连续相机路径 · 199帧</h2><div class="pair"><figure><video controls preload="metadata" style="width:100%" src="sequences/40k_native/yaw+0.mp4"></video><figcaption>原机位</figcaption></figure><figure><video controls preload="metadata" style="width:100%" src="sequences/40k_native/lat+1.mp4"></video><figcaption>固定横移 +1m</figcaption></figure></div><p class="muted">10Hz 原始时刻、原记录车辆状态、无扩散；连续相机路径可视化。</p></section>'''
    if (BASE/'sparse_depth_curve.png').exists():html+='''<section><h2>横移深度检查</h2><a href="sparse_depth_curve.png"><img style="aspect-ratio:auto" src="sparse_depth_curve.png" alt="两时刻同一稀疏测量支持上的横移深度偏差"></a><p class="muted">raw119、194，共用已归档的静态/道路稀疏测量支持，统计每帧 P90 后取两帧中位数。</p></section>'''
    if complete:
        execution='正式训练按原合同完成，40K权重已用于同机位渲染。'
    elif status:
        execution=status.get('execution','正式日志到step29343，完整可恢复状态保存到25K。')
    else:
        execution='原合同正式索引0…40000。'
    html+=f'''<section><details><summary>执行与恢复</summary><p>官方 DriveStudio e59bda4，seed 0。{execution}原 S1 和固定参考扩散无更新。</p><p>真实场景 smoke 超过600秒，完成增密、裁剪、透明度重置、误差缓存及冷加载。加载状态逐位一致；下一步严格逐位检查失败，固定输入原生CUDA重复也有浮点变化，实测归一化差 1.894e−6，工程准入改用64×FP32 epsilon界限，方法与科学画质判定未改。</p><p><a href="weights_and_runtime.json">已取回权重与运行依赖</a></p></details></section>'''
    (BASE/'analysis_fragment.html').write_text(html,encoding='utf-8');print('ACTUAL_ANALYSIS_NOTES',stage)
if __name__=='__main__':main()
