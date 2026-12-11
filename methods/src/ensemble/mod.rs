mod hub;
mod modified_execution;
pub mod qwen3_vl;

use candle_core::{DType, Device, Tensor, VulkanDevice};
use candle_nn::VarBuilder;
use candle_transformers::models::clip::{
    ClipConfig, ClipModel, text_model::ClipTextTransformer, vision_model::ClipVisionTransformer,
};
use std::fs;

use hub::Api;

use modified_execution::DeepImageModelHiddenStateExtraction;

struct ClipMember {
    pub model: ClipVisionTransformer,
    pub clip_config: ClipConfig,
    pub last_k: u32,
    pub device: Device,
    pub dtype: DType,
}

struct QwenMember {
    // Placeholder for now
}

pub struct EnsembleConfig {
    pub weights: Vec<f32>,
    pub model_ids: Vec<String>,
    pub image_k: Vec<u32>,
}

struct Ensemble {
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
                        clip_config: model_config,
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

    fn get_features(&self, chw_image: Option<Var, Tensor>) -> Result<Vec<Vec<Tensor>>> {
        // TODO
    }
}
