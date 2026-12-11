use anyhow::{Ok, Result};
use candle_core::Tensor;
use candle_transformers::models::clip::vision_model::ClipVisionTransformer;

use crate::ensemble::qwen3_vl::vision::Qwen3VLVisionModel;

#[derive(Debug, Clone, serde::Deserialize)]
pub struct QwenImageConfig {
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    // spatial merge size is stored in the model itself
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "min_pixels")]
    pub min_pixels: usize,
    #[serde(default = "max_pixels")]
    pub max_pixels: usize,
    #[serde(default = "image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "image_std")]
    pub image_std: [f32; 3],
}

fn smart_resize(
    h: usize,
    w: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let mut h_bar = ((h as f64 / factor as f64).round() as usize).max(1) * factor;
    let mut w_bar = ((w as f64 / factor as f64).round() as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) as f64 / max_pixels as f64).sqrt();
        h_bar = (((h as f64 / beta / factor as f64).floor() as usize).max(1)) * factor;
        w_bar = (((w as f64 / beta / factor as f64).floor() as usize).max(1)) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w) as f64).sqrt();
        h_bar = ((h as f64 * beta / factor as f64).ceil() as usize) * factor;
        w_bar = ((w as f64 * beta / factor as f64).ceil() as usize) * factor;
    }

    (h_bar, w_bar)
}

pub trait DeepImageModelHiddenStateExtraction {
    fn output_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Result<Vec<Tensor>>; // pixel_values = CHW tensor
}

impl DeepImageModelHiddenStateExtraction for ClipVisionTransformer {
    fn output_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Result<Vec<Tensor>> {
        let mut states = self.output_hidden_states(pixel_values)?;
        let skip = states.len().saturating_sub(k);
        Ok(states.split_off(skip))
    }
}

//TODO
impl DeepImageModelHiddenStateExtraction for Qwen3VLVisionModel {
    fn output_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Result<Vec<Tensor>> {
        match preprocessor_config {
            None => candle_core::bail!("Must supply a QwenImageConfig"),
            Some(x) => x,
        }
        let device = pixel_values.device();
        let (c, h, w) = pixel_values.dims3()?;

        if c != 3 {
            candle_core::bail!("Expected 3 channels (CHW), got {c}")
        }

        let mut states = self.output_hidden_states(xs, grid_thw, k)?;
    }
}

//pub trait ClipTextTransformerExt {
//    fn output_k_hidden_values(&self, input_ids: &Tensor, k: usize) -> Result<Vec<Tensor>>;
//}
//
//impl ClipTextTransformerExt for ClipTextTransformer {
//    fn output_k_hidden_values(&self, input_ids: &Tensor, k: usize) -> Result<Vec<Tensor>> {
//        let hidden_states = self.
//
//    }
//}
