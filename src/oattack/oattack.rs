use crate::oattack::models::MemberConfig;

pub struct AttackConfig {
    steps: u32,
    epsilon: f32,
    lr: f32,
    num_crops: u32,
    source_scale: (f32, f32),
    target_scale: (f32, f32),
    text_alpha: f32,
    distance_alpha: f32,
    variance_mode: String,
    visual_var_weight: f32,
    text_var_weight: f32,
    distance_var_weight: f32,
    safe_mode: bool,
    // ── captions (drive the text / safety objectives) ─────────────────────
    // Image captions: push adv towards target_caption, away from source_caption.
    source_captions: Vec<String>,
    target_captions: Vec<String>,
    // Safety captions: penalise drifting (relative to the source) towards
    safety_captions: Vec<String>,
}

impl Default for AttackConfig {
    fn default() -> Self {
        Self {
            steps: (300),
            epsilon: (16.0 / 255.0),
            lr: (1.0),
            num_crops: (10),
            source_scale: (0.55, 0.95),
            target_scale: (0.90, 1.00),
            text_alpha: (1.0),
            distance_alpha: (1.0),
            variance_mode: (String::from("subtract")),
            visual_var_weight: (1.0),
            text_var_weight: (1.0),
            distance_var_weight: (1.0),
            safe_mode: (true),
            safety_captions: (vec![String::from("NSFW")]),
            source_captions: (vec![]),
            target_captions: (vec![]),
        }
    }
}

pub struct OAttack {
    config: AttackConfig,
    members: Vec<MemberConfig>,
}
