# Vision Ecosystem Integration Adapters

Payload mappers compatible with `hasm_decision.packs.vision_pack.VisionDecisionRequest`:
- **VeloPath / `ai-road-damage-detection`**: maps pothole/crack detections to `scene_domain="road_damage"`.
- **`shelf-pulse-ai`**: maps empty shelf/stockout detections to `scene_domain="retail_shelf"`.
- **`ai-smart-camera` & `object-detector`**: maps person/smoke/intrusion detections to `scene_domain="smart_camera"`.
