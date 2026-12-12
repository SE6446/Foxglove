use anyhow::{Ok, Result};
use candle_core::{DType, Tensor};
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

pub fn chw_to_qwen_vl_inputs(chw: &Tensor, cfg: &QwenImageConfig) -> Result<(Tensor, Tensor)> {
    let device = chw.device();
    let (c, h, w) = chw.dims3()?;
    if c != 3 {
        candle_core::bail!("Expected 3 channels (CHW), got {c}");
    }

    let factor = cfg.patch_size * cfg.spatial_merge_size;
    let (resized_h, resized_w) = smart_resize(h, w, factor, cfg.min_pixels, cfg.max_pixels);

    // 1. Resize spatially (upsample_bilinear2d expects NCHW)
    let img = chw
        .to_dtype(DType::F32)?
        .unsqueeze(0)?
        .upsample_bilinear2d(resized_h, resized_w, false)?
        .squeeze(0)?; // [3, resized_h, resized_w]

    // 2. Rescale [0, 255] -> [0, 1] and normalize per channel (CLIP mean/std)
    let img = (img / 255.0)?;
    let mean = Tensor::from_slice(&cfg.image_mean, (3, 1, 1), device)?;
    let std = Tensor::from_slice(&cfg.image_std, (3, 1, 1), device)?;
    let img = img.broadcast_sub(&mean)?.broadcast_div(&std)?; // [3, H, W]

    // 3. Duplicate single image along temporal dimension to match `temporal_patch_size`
    // Shape becomes [temporal_patch_size, 3, H, W]
    let patches = img
        .unsqueeze(0)?
        .repeat(&[cfg.temporal_patch_size, 1, 1, 1])?;

    let grid_t = 1usize; // Since T == temporal_patch_size, grid_t = T / temporal_patch_size = 1
    let grid_h = resized_h / cfg.patch_size;
    let grid_w = resized_w / cfg.patch_size;
    let merge = cfg.spatial_merge_size;
    let p = cfg.patch_size;

    // 4. Reshape & permute to match Hugging Face's exact patch ordering:
    // From: [grid_t, temporal_patch_size, C, grid_h/merge, merge, p, grid_w/merge, merge, p]
    // To:   [grid_t, grid_h/merge, grid_w/merge, merge, merge, C, temporal_patch_size, p, p]
    let patches = patches.reshape((
        grid_t,
        cfg.temporal_patch_size,
        c,
        grid_h / merge,
        merge,
        p,
        grid_w / merge,
        merge,
        p,
    ))?;

    let patches = patches.permute((0, 3, 6, 4, 7, 2, 1, 5, 8))?.contiguous()?;

    // 5. Flatten into [num_patches, C * temporal_patch_size * patch_size * patch_size]
    let num_patches = grid_t * grid_h * grid_w;
    let patch_dim = c * cfg.temporal_patch_size * p * p;
    let pixel_values = patches.reshape((num_patches, patch_dim))?;

    // 6. Build `image_grid_thw` tensor of shape [1, 3] with U32 / I64 dtype
    let grid_thw = Tensor::from_slice(
        &[grid_t as u32, grid_h as u32, grid_w as u32],
        (1, 3),
        device,
    )?;

    Ok((pixel_values, grid_thw))
}

pub trait DeepClipModelHiddenStateExtraction {
    fn output_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Result<Vec<Tensor>>; // pixel_values = CHW tensor
}

pub trait DeepQwenModelHiddenStateExtraction {
    fn output_k_hidden_states(
        &self,
        pixel_values: &Tensor,
        image_grid_thw: &Tensor,
        k: usize,
    ) -> Result<Vec<Tensor>>;
}

impl DeepClipModelHiddenStateExtraction for ClipVisionTransformer {
    fn output_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Result<Vec<Tensor>> {
        let mut states = self.output_hidden_states(pixel_values)?;
        let skip = states.len().saturating_sub(k);
        Ok(states.split_off(skip))
    }
}

//TODO
impl DeepQwenModelHiddenStateExtraction for Qwen3VLVisionModel {
    fn output_k_hidden_states(
        &self,
        pixel_values: &Tensor,
        image_grid_thw: &Tensor,
        k: usize,
    ) -> Result<Vec<Tensor>> {
        let mut states = self.output_hidden_states(pixel_values, image_grid_thw, k)?;
        Ok(states)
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
