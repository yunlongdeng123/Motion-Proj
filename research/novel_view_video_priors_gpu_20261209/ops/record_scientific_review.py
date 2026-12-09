"""Record qualitative review separately from immutable generation receipts."""
from pathlib import Path
import json
MEDIA=Path('D:/worldsim_artifacts/ReCamDriving_scene065_key40_20261209/media')
review=dict(status='AGENT_VISUAL_REVIEW_COMPLETED_GEOMETRY_VALIDATION_PENDING',human_verdict=None,
 agent_summary='ReCamDriving在四个横移条件下明显减少近车碎裂、彩色拖影和杆件伪影。逐帧检查的白车40帧序列中，车型、后窗与灯组基本保持，未见明显换车或重复白车；±2m的外观改善尤其清楚。',
 route_recommendation='建议优先推进“视频先验离线修复 → 多视角与深度一致性筛选 → 三维场景绑定”。下一轮以实测LiDAR约束验证车体位置、道路与占用，并用StreetCrafter作独立几何对照；PRG级融合后置。',
 dimensions=dict(identity='四个偏移各40帧的车体序列中，白色Mazda SUV的主要身份特征保持；未见明显替换车型或重复白车。',
 shape='白车、前方黑皮卡与邻车的彩色碎片和拖影明显减少，后窗、尾灯及车侧轮廓更完整；属于定性外观改善。',
 geometry='关键帧可见车体与独立三维投影包络大体相容。下一步用实测深度、跨视角重投影和占用核验验证三维绑定。',
 road_markings='全景抽帧中的长白线更直、更连贯，未见明显整段跳换。生成后的标线位置与新补全表面仍需独立几何核验。'),
 scope=dict(scene='scene-065',raw=[104,143],offsets_right_m=[-1,1,-2,2],vehicle_roi_frames_reviewed=160,
            scene_samples_per_offset=8,independent_reviewer='关键帧另有独立复核',
            temporal_decode='FFmpeg逐帧解码，四例各40个不同标题摘要，原始视频未改'),
 evidence={f'right{x:+g}':dict(vehicle40=f'temporal_verified/right{x:+g}_vehicle40.jpg',scene8=f'temporal_verified/right{x:+g}_scene8.jpg') for x in [-1,1,-2,2]},
 performance=dict(formal_worker_elapsed_total_s=6369.478,formal_native_frames_per_clip=121,formal_clips=4,
                  mean_native_clip_seconds=1592.3695,native_generated_fps=121/1592.3695,relative_to_10hz=1592.3695/12.1,
                  total_sampling_cuda_s=10696.3536,total_worker_elapsed_s=11122.8871,peak_reserved_bytes=14835253248),
 next_steps=['多偏移修复结果的跨视角重投影与实测深度一致性筛选','把可靠修复监督绑定到背景与规范空间车辆高斯，碰撞仍由实测几何支持','完成StreetCrafter同40帧独立LiDAR条件对照'],
 deferred=['未进行三维场景再训练或新视频模型训练','未开展StreetCrafter或PRG神经推理','未完成因果闭环与实时生成验收'],
 quality_scores=None)
(MEDIA/'scientific_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# Early browser captures were stale and are excluded from the published review.
bad=MEDIA/'temporal_review'
if bad.exists():(bad/'DO_NOT_USE.json').write_text(json.dumps(dict(valid=False,reason='browser canvas retained stale frame; replaced with FFmpeg-decoded temporal_verified',published=False),indent=2)+'\n')
print(review['status'])
