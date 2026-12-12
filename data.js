window.STUDY = {
  "updated": "2026-12-12",
  "selection": "scene-065 · 精选正前视扩散输出与独立配对制动实验",
  "video_study": {
    "scene": "scene-065",
    "training_step": 35000,
    "camera_motion": "original pose",
    "source": "https://github.com/yunlongdeng123/Motion-Proj/blob/e2efe62616016e0dd7fb87697878c4e5f91bcd51/deliverables/research/S1_front3_recam199_20261211/checks/final_delivery_validation.json",
    "keep": "ReCamDriving",
    "remove": "Qwen layered edit + ReCamDriving",
    "manifest_sha256": "bc468091856565f8d41b0a19359b0ed64c35baa1bc6f822257c5e8817188071e",
    "clips": [
      {
        "id": "junction",
        "frame_range_inclusive": [
          119,
          150
        ],
        "frame_count": 32,
        "fps": 10,
        "stages": {
          "keep": "media/recam/front/w078_198",
          "remove": "media/delete_recam/front/w078_198"
        },
        "sha256": "593c7047247f7925302053965358ecb077ce5b5d47940c535b441d11f18fe595",
        "poster_sha256": {
          "keep": "0ae9bac2f981a3e94b4277e678308119abb632b492ba68cd7d18f0beb34c17c6",
          "remove": "0a27ac35736c4c74d25b5bab33f060c39be28c0a545067c78d4a13d5e540016e"
        }
      },
      {
        "id": "approach",
        "frame_range_inclusive": [
          4,
          28
        ],
        "frame_count": 25,
        "fps": 10,
        "stages": {
          "keep": "media/recam/front/w000_120",
          "remove": "media/delete_recam/front/w000_120"
        },
        "sha256": "4f6bc5a60ec1504e68cf1ef19d284eba2a29775b9c75770cb00899a97f1294be",
        "poster_sha256": {
          "keep": "cd585e982bb02462b2b4ba874b04e4ab66e79941b96dc93e7333a140bd026b88",
          "remove": "841111fc9d4add9a5e084cf411f3b78ab0157358680a8e9ab1a943f7b6ba84fe"
        }
      }
    ]
  },
  "feedback_study": {
    "scene": "scene-065",
    "source_frames_inclusive": [
      70,
      150
    ],
    "sample_period_s": 0.1,
    "traffic_policy": "TrajectoryIDMPolicy",
    "sensor": "ReCam RGB-D reprojection, SSDLite with 3D box association",
    "physics": "custom kinematics with measured geometry",
    "cases": [
      "blind",
      "brake",
      "native",
      "oracle",
      "recam",
      "yield"
    ],
    "rear_reference_extension_m": 90,
    "baseline_final_gap_m": 2.0264585291819266,
    "baseline_ego_contact": false,
    "first_contact_without_vision_matches_s": 2.291666666666667,
    "scripted_merge_requests_blocked": 40,
    "brake_test": {
      "acceleration_m_s2": -3,
      "start_s": 1.5,
      "end_s_exclusive": 3,
      "first_changed_image_s": 1.6,
      "rear_position_threshold_m": 1e-06,
      "first_rear_response_s": 1.7,
      "peak_xy_difference_m": 1.173537,
      "peak_time_s": 4.4,
      "source": "内部配对实验",
      "rear_xy_distances_m": [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.001181,
        0.005265,
        0.01376,
        0.027972,
        0.048716,
        0.076923,
        0.112906,
        0.156921,
        0.209577,
        0.270696,
        0.338744,
        0.411318,
        0.486483,
        0.563092,
        0.639239,
        0.712673,
        0.782521,
        0.848179,
        0.909116,
        0.964779,
        1.014234,
        1.057114,
        1.093306,
        1.122663,
        1.145207,
        1.161065,
        1.17042,
        1.173537,
        1.170816,
        1.162703,
        1.149642,
        1.134097,
        1.118656,
        1.102674,
        1.084654,
        1.064318,
        1.042454,
        1.02048,
        0.998334,
        0.975502,
        0.952419,
        0.929195,
        0.905908,
        0.88259,
        0.859261,
        0.83594,
        0.812638,
        0.789367,
        0.766144,
        0.742986,
        0.719909,
        0.696925,
        0.674055,
        0.651324,
        0.628749,
        0.606357,
        0.584169,
        0.562211,
        0.54051,
        0.519093,
        0.497988,
        0.477218,
        0.456814,
        0.436803
      ]
    },
    "online_rendering": {
      "training_step": 35000,
      "integration": "ReCam appearance only where depth and object identity agree",
      "first_rear_response_s": 1.7,
      "peak_xy_difference_m": 1.1995512533232586,
      "first_contact_without_vision_matches_s": 2.291666666666667,
      "fixed_state_comparison": {
        "states": 81,
        "byte_identical_base_views": 243,
        "matched_frame_counts": {
          "A9": {
            "native": 81,
            "recam": 81
          },
          "A3": {
            "native": 81,
            "recam": 52
          }
        },
        "A3_candidate_analysis": {
          "frames": 29,
          "iou_strictly_above": 0.18,
          "confidence_threshold": 0.3,
          "per_frame_max_confidence_range": [
            0.2060786336660385,
            0.2956398129463196
          ]
        }
      }
    }
  },
  "streetworld_bullet_crosscheck": {
    "scene": "scene-065",
    "terrain": "flat plane",
    "sensing": "3-camera ReCam RGB-D with geometry-assisted matching",
    "peak_xy_difference_m": 1.458374,
    "first_rear_response_s": 1.7,
    "first_contact_without_vision_matches_s": 2.1
  }
};
