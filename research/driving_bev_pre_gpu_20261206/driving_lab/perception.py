"""Lossless box capture through the model's box API; no fabricated detections."""
import numpy as np


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def hull(points):
    xy = sorted(set(tuple(v[:2]) for v in points))
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for p in xy:
        while len(lower)>=2 and cross(lower[-2], lower[-1], p)<=0:
            lower.pop()
        lower.append(p)
    for p in reversed(xy):
        while len(upper)>=2 and cross(upper[-2], upper[-1], p)<=0:
            upper.pop()
        upper.append(p)
    return [list(v) for v in lower[:-1]+upper[:-1]]


def capture_result(result, physical, classes=()):
    points = result.get('pts_bbox', {})
    boxes = points.get('boxes_3d')
    if boxes is None:
        return dict(available=False, reason='model_result_has_no_boxes_3d', recorded_keys=list(points))
    if not hasattr(boxes, 'corners'):
        return dict(available=False, reason='box_object_has_no_corner_api')
    corners = array(boxes.corners)
    scores = array(points.get('scores_3d', np.ones(len(corners))))
    labels = array(points.get('labels_3d', np.full(len(corners), -1)))
    track_ids = points.get('track_ids', points.get('track_ids_3d'))
    track_ids = None if track_ids is None else array(track_ids)
    T = np.asarray(physical['pose_world']) @ np.asarray(physical['T_ego_from_model_lidar'])
    world = corners @ T[:3, :3].T+T[:3, 3]
    outputs = []
    for i in range(len(corners)):
        label = int(labels[i])
        outputs.append(dict(corners_model_lidar=corners[i].tolist(), corners_world=world[i].tolist(),
            footprint_world=hull(world[i]),
            score=float(scores[i]), label=label, class_name=classes[label] if 0 <= label < len(classes) else str(label),
            track_id=None if track_ids is None else int(track_ids[i])))
    return dict(available=True, boxes=outputs, reference='model LiDAR box.corners API -> calibrated vehicle -> metric world',
                source='actual neural pts_bbox output', world_transform=T.tolist(), fabricated=False)


class ForwardTap:
    def __init__(self, module):
        self.wrapped = module
        self.last_result = None

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def __call__(self, *args, **kwargs):
        result = self.wrapped(*args, **kwargs)
        self.last_result = result[0] if isinstance(result, (list, tuple)) else result
        return result


def install_capture(policy):
    tap = ForwardTap(policy.model)
    policy.model = tap
    original = policy.infer
    classes = getattr(tap.module, 'CLASSES', ())
    def infer(raw):
        try:
            plan, extra = original(raw)
            extra['perception'] = capture_result(tap.last_result, raw[1]['physical'], classes)
            return plan, extra
        finally:
            tap.last_result = None
    policy.infer = infer
    policy.provenance['perception_capture'] = 'forward tap; exact box corner API; plan math unchanged'

