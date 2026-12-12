use crate::ensemble::Ensemble;

struct AttackConfig {
    steps: u32,
    epsilon: f32,
    // Other parameters, every attack type will have an Attack Config
}

//Implement cosine sim while we're at it in here.

trait ExecuteAttack {
    fn run(&self, ensemble: Ensemble) {} // Take in an image of some kind, output an image. Simple as that
}
