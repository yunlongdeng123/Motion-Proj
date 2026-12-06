"""Link the earlier CPU methods page to actual GPU results; retain its CPU metrics."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[1]
CPU=WORKSPACE/'deliverables/research/hugsim_control_alignment_20261207'
GPU=WORKSPACE/'deliverables/research/hugsim_control_alignment_gpu_20261207'


def main():
    for path in [ROOT/'report_template.html',CPU/'index.html']:
        text=path.read_text(encoding='utf-8')
        text=text.replace('CPU 审计完成 · GPU 待复验','CPU 审计完成 · GPU 闭环结果已更新')
        text=text.replace('已准备的 GPU 配对队列','已完成的 GPU 配对队列')
        text=text.replace('GPU 接线包已在本地组装。AutoDL 沿用上轮交付后的关机状态，本轮未执行 SSH 或电源操作。','真实 GPU smoke 616.3 秒与 25 回合配对已完成。<a href="../hugsim_control_alignment_gpu_20261207/index.html">查看真实 GPU 闭环、碰撞与识别工作台</a>。')
        text=text.replace('GPU smoke 与正式闭环仍待开卡复验。','真实 GPU 的后续结果见独立工作台。')
        path.write_text(text,encoding='utf-8')
    summary=json.loads((CPU/'analysis_summary.json').read_text(encoding='utf-8'))
    summary.update(status='CPU_COMPLETE_GPU_FOLLOWUP_COMPLETE',scope='CPU frozen-plan results; neural inference counts for the GPU follow-up are separate',gpu_followup='../hugsim_control_alignment_gpu_20261207/index.html')
    (CPU/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ROOT/'analysis_summary.json').write_bytes((CPU/'analysis_summary.json').read_bytes())
    analysis=json.loads((GPU/'gpu_analysis.json').read_text(encoding='utf-8'))
    rows=analysis['formal_episodes'];means={m:sum(r['mean_committed_error_m'] for r in rows if r['scene']=='scene-065' and r['method']==m)/4 for m in ['native_fullsolve','aligned_plant','aligned_gyro_lidar','control_origin_compensated']}
    result=dict(status='GPU_COMPLETE_WITH_SCIENTIFIC_FAILURES',formal_episodes=25,engineering_episodes=7,neural_forwards=505,formal_neural_forwards=309,smoke_seconds=analysis['smoke']['actual_wall_seconds'],scene065_mean_tracking_m=means,scene065_collision_cases=20,public_route_deviation_cases=5,static_vegetation_collision_cases=17,dynamic_contact_cases=3,default_promoted=False)
    for path in [ROOT/'gpu_result_summary.json',GPU/'gpu_result_summary.json']:path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
