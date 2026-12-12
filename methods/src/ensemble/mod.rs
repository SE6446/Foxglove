mod hub;
mod modified_execution;
mod qwen3_vl;

use anyhow::Ok;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::VarBuilder;
use candle_transformers::models::clip::{
    ClipConfig, ClipModel, text_model::ClipTextTransformer, vision_model::ClipVisionTransformer,
};
use std::fs;

use hub::Api;

use crate::ensemble::{
    modified_execution::{
        DeepClipModelHiddenStateExtraction, QwenImageConfig, chw_to_qwen_vl_inputs,
    },
    qwen3_vl::{config::VisionConfig, vision::Qwen3VLVisionModel},
};

trait Member {
    fn get_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Vec<Tensor>;
}

struct ClipMember {
    pub model: ClipVisionTransformer,
    pub model_config: ClipConfig,
    pub last_k: u32,
    pub device: Device,
    pub dtype: DType,
}

impl Member for ClipMember {
    fn get_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Vec<Tensor> {
        let mut states = self.model.output_k_hidden_states(pixel_values, k)?;
        return states;
    }
}

struct QwenMember {
    pub model: Qwen3VLVisionModel,
    pub model_config: VisionConfig,
    pub image_config: QwenImageConfig,
}

impl Member for QwenMember {
    fn get_k_hidden_states(&self, pixel_values: &Tensor, k: usize) -> Vec<Tensor> {
        let (pixel_values, image_grid_thw) =
            chw_to_qwen_vl_inputs(pixel_values, &self.image_config)?;
        let states = self
            .model
            .output_hidden_states(&pixel_values, &image_grid_thw, k)?;
        return states;
    }
}

pub struct EnsembleConfig {
    pub weights: Vec<f32>,
    pub model_ids: Vec<String>,
    pub image_k: Vec<u32>,
}

pub struct Ensemble {
    pub weights: Vec<f32>,
    pub clip_members: Vec<ClipMember>,
    pub qwen_members: Vec<QwenMember>, //currently a no-op
    pub image_k: Vec<u32>,
}

impl Ensemble {
    fn new(config: EnsembleConfig, device: Device, dtype: DType) -> Result<Self> {
        if config.weights.len() != config.model_ids.len()
            || config.image_k.len() != config.model_ids.len()
        {
            candle_core::bail!("mismatch in config")
        }

        let mut clip_members: Vec<ClipMember>;

        let mut qwen_members: Vec<QwenMember>;

        let mut weights: Vec<f32>;

        for model in config.model_ids {
            let api = Api::new()?;
            let repo = api.model(model);
            let config_path = repo.get("config.json").map_err(candle_core::Error::wrap)?;

            let config_str = fs::read_to_string(config_path)?;
            let model_config = serde_json::from_str(&config_str)?;

            let index = 0;

            if let Some(model_type) = model_config["model_type"].as_str() {
                if model_type.contains("clip") {
                    let model_config = model_config["vision_config"];
                    // just download model.safetensors. surely this cannot go wrong
                    let weights_path = repo
                        .get("model.safetensors")
                        .map_err(candle_core::Error::wrap)?;
                    let vb = unsafe {
                        VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device)?
                            .pp("vision_model")
                        // TODO Note: for now we only expect: laion/CLIP-ViT-L-14-laion2B-s32B-b82K, laion/CLIP-ViT-H-14-laion2B-s32B-b79K and, laion/CLIP-ViT-g-14-laion2B-s12B-b42K.
                        // These only provide vision_model as the address of the vision heads, for now we only need th vision heads.
                        // For true extensibility we should in the future add an option to load the whole model. And to support HF CLiP and not just OpenCLiP/Openai (hua-pto) CLiP.
                    };
                    let model = ClipVisionTransformer::new(vb, &model_config)?;

                    let member = ClipMember {
                        model,
                        model_config,
                        last_k: config.image_k[index],
                        device,
                        dtype,
                    };
                    clip_members.push(member);
                } else if model_type.contains("qwen3_vl") {
                    // check if there is an index, if not, download model.safetensors
                    // Here we can be safe that they use safetensors and the same format, this is the most llama standardisation universe.
                    candle_core::bail!("Not implemented")
                } else {
                    candle_core::bail!("Error")
                }
            }
        }

        Ok(Self {
            weights,
            clip_members,
            qwen_members,
            image_k: config.image_k,
        })
    }

    fn get_features(&self, chw_image: Tensor) -> Result<Vec<Vec<Tensor>>> {
        let mut features: Vec;
        let index = 0;
        for model in self.clip_members {
            let states = model.get_k_hidden_states(&chw_image, self.image_k[index] as usize); //unsafe, we have no gurantee that there is a valid entry there.
            features.push(states);
        }
        for model in self.qwen_members {
            let states = model.get_k_hidden_states(&chw_image, self.image_k[index] as usize); //unsafe, we have no gurantee that there is a valid entry there.
            features.push(states);
        }
        Ok(features)
    }
}
