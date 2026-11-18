use burn::{
    module::{Module, Param},
    nn::{
        Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, RmsNorm,
        RmsNormConfig,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Device, Int, Tensor, activation},
};
use burn_store::{
    ApplyResult, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, SafetensorsStoreError,
};

#[derive(Default, Debug)]
pub struct MemberConfig {
    kind: String,
    model_id: String,
    hidden_states_depth: u32,
    text_last_k: u32,
    revision: String,
    dropout_min: f32,
    dropout_max: f32,
    use_text: bool,
}

// ============================================================================
// PART 1: FULL HUGGING FACE CLIP MODEL (Burn 0.22 Generic-Free API)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ClipConfig {
    pub vision_embed_dim: usize,
    pub vision_intermediate_size: usize,
    pub vision_num_layers: usize,
    pub vision_num_heads: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub text_embed_dim: usize,
    pub text_intermediate_size: usize,
    pub text_num_layers: usize,
    pub text_num_heads: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub projection_dim: usize,
}

impl ClipConfig {
    pub fn vit_base_patch32() -> Self {
        Self {
            vision_embed_dim: 768,
            vision_intermediate_size: 3072,
            vision_num_layers: 12,
            vision_num_heads: 12,
            image_size: 224,
            patch_size: 32,
            text_embed_dim: 512,
            text_intermediate_size: 2048,
            text_num_layers: 12,
            text_num_heads: 8,
            vocab_size: 49408,
            max_position_embeddings: 77,
            projection_dim: 512,
        }
    }
}

#[derive(Module, Debug)]
pub struct ClipVisionEmbeddings {
    pub class_embedding: Param<Tensor<1>>,
    pub patch_embedding: Conv2d,
    pub position_embedding: Embedding,
}

impl ClipVisionEmbeddings {
    pub fn new(cfg: &ClipConfig, device: &Device) -> Self {
        let num_patches = (cfg.image_size / cfg.patch_size).pow(2);
        let num_positions = num_patches + 1;
        Self {
            class_embedding: Param::from_tensor(Tensor::zeros([cfg.vision_embed_dim], device)),
            patch_embedding: Conv2dConfig::new(
                [3, cfg.vision_embed_dim],
                [cfg.patch_size, cfg.patch_size],
            )
            .with_stride([cfg.patch_size, cfg.patch_size])
            .with_bias(false)
            .init(device),
            position_embedding: EmbeddingConfig::new(num_positions, cfg.vision_embed_dim)
                .init(device),
        }
    }

    pub fn forward(&self, pixel_values: Tensor<4>) -> Tensor<3> {
        let [batch_size, _, _, _] = pixel_values.dims();
        let device = pixel_values.device();

        let patch_embeds = self.patch_embedding.forward(pixel_values);
        let [_, embed_dim, gh, gw] = patch_embeds.dims();
        let num_patches = gh * gw;
        let patch_embeds = patch_embeds
            .reshape([batch_size, embed_dim, num_patches])
            .swap_dims(1, 2);

        let class_embeds = self
            .class_embedding
            .val()
            .unsqueeze::<3>()
            .expand([batch_size, 1, embed_dim]);

        let embeddings = Tensor::cat(vec![class_embeds, patch_embeds], 1);
        let pos_ids = Tensor::<1, Int>::arange(0..(num_patches + 1) as i64, &device)
            .unsqueeze::<2>()
            .expand([batch_size, num_patches + 1]);

        embeddings + self.position_embedding.forward(pos_ids)
    }
}

#[derive(Module, Debug)]
pub struct ClipTextEmbeddings {
    pub token_embedding: Embedding,
    pub position_embedding: Embedding,
}

impl ClipTextEmbeddings {
    pub fn new(cfg: &ClipConfig, device: &Device) -> Self {
        Self {
            token_embedding: EmbeddingConfig::new(cfg.vocab_size, cfg.text_embed_dim).init(device),
            position_embedding: EmbeddingConfig::new(
                cfg.max_position_embeddings,
                cfg.text_embed_dim,
            )
            .init(device),
        }
    }

    pub fn forward(&self, input_ids: Tensor<2, Int>) -> Tensor<3> {
        let [batch_size, seq_len] = input_ids.dims();
        let device = input_ids.device();
        let pos_ids = Tensor::<1, Int>::arange(0..seq_len as i64, &device)
            .unsqueeze::<2>()
            .expand([batch_size, seq_len]);
        self.token_embedding.forward(input_ids) + self.position_embedding.forward(pos_ids)
    }
}

#[derive(Module, Debug)]
pub struct ClipAttention {
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub q_proj: Linear,
    pub out_proj: Linear,
    #[module(skip)]
    pub num_heads: usize,
    #[module(skip)]
    pub head_dim: usize,
}

impl ClipAttention {
    pub fn new(embed_dim: usize, num_heads: usize, device: &Device) -> Self {
        Self {
            k_proj: LinearConfig::new(embed_dim, embed_dim).init(device),
            v_proj: LinearConfig::new(embed_dim, embed_dim).init(device),
            q_proj: LinearConfig::new(embed_dim, embed_dim).init(device),
            out_proj: LinearConfig::new(embed_dim, embed_dim).init(device),
            num_heads,
            head_dim: embed_dim / num_heads,
        }
    }

    pub fn forward(&self, x: Tensor<3>, causal_mask: Option<Tensor<4>>) -> Tensor<3> {
        let [b, seq_len, embed_dim] = x.dims();
        let scale = (self.head_dim as f32).sqrt().recip();

        let q = self
            .q_proj
            .forward(x.clone())
            .reshape([b, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(x.clone())
            .reshape([b, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x)
            .reshape([b, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let mut attn_weights = (q * scale).matmul(k.swap_dims(2, 3));
        if let Some(mask) = causal_mask {
            attn_weights = attn_weights + mask;
        }
        let attn_probs = activation::softmax(attn_weights, 3);
        let context = attn_probs
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, seq_len, embed_dim]);

        self.out_proj.forward(context)
    }
}

#[derive(Module, Debug)]
pub struct ClipMlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl ClipMlp {
    pub fn new(embed_dim: usize, intermediate_size: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(embed_dim, intermediate_size).init(device),
            fc2: LinearConfig::new(intermediate_size, embed_dim).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = self.fc1.forward(x);
        let h = h.clone() * activation::sigmoid(h * 1.702);
        self.fc2.forward(h)
    }
}

#[derive(Module, Debug)]
pub struct ClipEncoderLayer {
    pub self_attn: ClipAttention,
    pub layer_norm1: LayerNorm,
    pub mlp: ClipMlp,
    pub layer_norm2: LayerNorm,
}

impl ClipEncoderLayer {
    pub fn new(
        embed_dim: usize,
        intermediate_size: usize,
        num_heads: usize,
        device: &Device,
    ) -> Self {
        Self {
            self_attn: ClipAttention::new(embed_dim, num_heads, device),
            layer_norm1: LayerNormConfig::new(embed_dim)
                .with_epsilon(1e-5)
                .init(device),
            mlp: ClipMlp::new(embed_dim, intermediate_size, device),
            layer_norm2: LayerNormConfig::new(embed_dim)
                .with_epsilon(1e-5)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>, causal_mask: Option<Tensor<4>>) -> Tensor<3> {
        let residual = x.clone();
        let x = residual
            + self
                .self_attn
                .forward(self.layer_norm1.forward(x), causal_mask);
        let residual = x.clone();
        residual + self.mlp.forward(self.layer_norm2.forward(x))
    }
}

#[derive(Module, Debug)]
pub struct ClipEncoder {
    pub layers: Vec<ClipEncoderLayer>,
}

impl ClipEncoder {
    pub fn new(
        num_layers: usize,
        embed_dim: usize,
        intermediate_size: usize,
        num_heads: usize,
        device: &Device,
    ) -> Self {
        let layers = (0..num_layers)
            .map(|_| ClipEncoderLayer::new(embed_dim, intermediate_size, num_heads, device))
            .collect();
        Self { layers }
    }

    pub fn forward(&self, mut x: Tensor<3>, causal_mask: Option<Tensor<4>>) -> Tensor<3> {
        for layer in &self.layers {
            x = layer.forward(x, causal_mask.clone());
        }
        x
    }
}

#[derive(Module, Debug)]
pub struct ClipVisionTransformer {
    pub embeddings: ClipVisionEmbeddings,
    pub pre_layrnorm: LayerNorm,
    pub encoder: ClipEncoder,
    pub post_layernorm: LayerNorm,
}

impl ClipVisionTransformer {
    pub fn new(cfg: &ClipConfig, device: &Device) -> Self {
        Self {
            embeddings: ClipVisionEmbeddings::new(cfg, device),
            pre_layrnorm: LayerNormConfig::new(cfg.vision_embed_dim)
                .with_epsilon(1e-5)
                .init(device),
            encoder: ClipEncoder::new(
                cfg.vision_num_layers,
                cfg.vision_embed_dim,
                cfg.vision_intermediate_size,
                cfg.vision_num_heads,
                device,
            ),
            post_layernorm: LayerNormConfig::new(cfg.vision_embed_dim)
                .with_epsilon(1e-5)
                .init(device),
        }
    }

    pub fn forward(&self, pixel_values: Tensor<4>) -> (Tensor<3>, Tensor<2>) {
        let x = self.embeddings.forward(pixel_values);
        let x = self.pre_layrnorm.forward(x);
        let seq_out = self.encoder.forward(x, None);

        let [b, _, d] = seq_out.dims();
        let cls_token = seq_out.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
        let pooled = self.post_layernorm.forward(cls_token);
        (seq_out, pooled)
    }
}

#[derive(Module, Debug)]
pub struct ClipTextTransformer {
    pub embeddings: ClipTextEmbeddings,
    pub encoder: ClipEncoder,
    pub final_layer_norm: LayerNorm,
}

impl ClipTextTransformer {
    pub fn new(cfg: &ClipConfig, device: &Device) -> Self {
        Self {
            embeddings: ClipTextEmbeddings::new(cfg, device),
            encoder: ClipEncoder::new(
                cfg.text_num_layers,
                cfg.text_embed_dim,
                cfg.text_intermediate_size,
                cfg.text_num_heads,
                device,
            ),
            final_layer_norm: LayerNormConfig::new(cfg.text_embed_dim)
                .with_epsilon(1e-5)
                .init(device),
        }
    }

    pub fn forward(&self, input_ids: Tensor<2, Int>) -> Tensor<3> {
        let [_, seq_len] = input_ids.dims();
        let device = input_ids.device();
        let x = self.embeddings.forward(input_ids);

        let mask = Tensor::<2>::full([seq_len, seq_len], -1e9, &device)
            .triu(1)
            .unsqueeze::<4>();

        let x = self.encoder.forward(x, Some(mask));
        self.final_layer_norm.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct ClipModel {
    pub text_model: ClipTextTransformer,
    pub vision_model: ClipVisionTransformer,
    pub visual_projection: Linear,
    pub text_projection: Linear,
    pub logit_scale: Param<Tensor<1>>,
}

impl ClipModel {
    pub fn new(cfg: &ClipConfig, device: &Device) -> Self {
        Self {
            text_model: ClipTextTransformer::new(cfg, device),
            vision_model: ClipVisionTransformer::new(cfg, device),
            visual_projection: LinearConfig::new(cfg.vision_embed_dim, cfg.projection_dim)
                .with_bias(false)
                .init(device),
            text_projection: LinearConfig::new(cfg.text_embed_dim, cfg.projection_dim)
                .with_bias(false)
                .init(device),
            logit_scale: Param::from_tensor(Tensor::from_floats([2.6592], device)),
        }
    }

    pub fn get_image_features(&self, pixel_values: Tensor<4>) -> Tensor<2> {
        let (_, pooled) = self.vision_model.forward(pixel_values);
        let embeds = self.visual_projection.forward(pooled);
        let norm = embeds
            .clone()
            .powf_scalar(2.0)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1e-12);
        embeds / norm
    }
}

// ============================================================================
// PART 2: QWEN2-VL / QWEN2.5-VL VISION TOWER (Burn 0.22 Generic-Free API)
// ============================================================================

#[derive(Clone, Debug)]
pub struct QwenVisionConfig {
    pub depth: usize,
    pub embed_dim: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
}

impl QwenVisionConfig {
    pub fn qwen2_5_vl() -> Self {
        Self {
            depth: 32,
            embed_dim: 1280,
            intermediate_size: 3420,
            num_heads: 16,
            in_channels: 3,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 3584,
        }
    }
}

#[derive(Module, Debug)]
pub struct QwenPatchEmbed {
    pub proj: Linear,
}

impl QwenPatchEmbed {
    pub fn new(cfg: &QwenVisionConfig, device: &Device) -> Self {
        let patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        Self {
            proj: LinearConfig::new(patch_dim, cfg.embed_dim)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn forward(&self, hidden_states: Tensor<2>) -> Tensor<2> {
        self.proj.forward(hidden_states)
    }
}

pub fn rotate_half(x: Tensor<3>) -> Tensor<3> {
    let [n, h, d] = x.dims();
    let half = d / 2;
    let x1 = x.clone().slice([0..n, 0..h, 0..half]);
    let x2 = x.slice([0..n, 0..h, half..d]);
    Tensor::cat(vec![x2.neg(), x1], 2)
}

pub fn apply_rotary_pos_emb_vision(
    q: Tensor<3>,
    k: Tensor<3>,
    cos: Tensor<2>,
    sin: Tensor<2>,
) -> (Tensor<3>, Tensor<3>) {
    let cos = cos.unsqueeze_dim::<3>(1);
    let sin = sin.unsqueeze_dim::<3>(1);
    let q_embed = (q.clone() * cos.clone()) + (rotate_half(q) * sin.clone());
    let k_embed = (k.clone() * cos) + (rotate_half(k) * sin);
    (q_embed, k_embed)
}

#[derive(Module, Debug)]
pub struct QwenVisionAttention {
    pub qkv: Linear,
    pub proj: Linear,
    #[module(skip)]
    pub num_heads: usize,
    #[module(skip)]
    pub head_dim: usize,
}

impl QwenVisionAttention {
    pub fn new(embed_dim: usize, num_heads: usize, device: &Device) -> Self {
        Self {
            qkv: LinearConfig::new(embed_dim, embed_dim * 3)
                .with_bias(true)
                .init(device),
            proj: LinearConfig::new(embed_dim, embed_dim)
                .with_bias(true)
                .init(device),
            num_heads,
            head_dim: embed_dim / num_heads,
        }
    }

    pub fn forward(
        &self,
        x: Tensor<2>,
        cos: Tensor<2>,
        sin: Tensor<2>,
        cu_seqlens: &[usize],
    ) -> Tensor<2> {
        let [seq_len, embed_dim] = x.dims();
        let qkv = self
            .qkv
            .forward(x)
            .reshape([seq_len, 3, self.num_heads, self.head_dim]);

        let q = qkv
            .clone()
            .slice([0..seq_len, 0..1, 0..self.num_heads, 0..self.head_dim])
            .reshape([seq_len, self.num_heads, self.head_dim]);
        let k = qkv
            .clone()
            .slice([0..seq_len, 1..2, 0..self.num_heads, 0..self.head_dim])
            .reshape([seq_len, self.num_heads, self.head_dim]);
        let v = qkv
            .slice([0..seq_len, 2..3, 0..self.num_heads, 0..self.head_dim])
            .reshape([seq_len, self.num_heads, self.head_dim]);

        let (q, k) = apply_rotary_pos_emb_vision(q, k, cos, sin);
        let scale = (self.head_dim as f32).sqrt().recip();

        let mut chunks = Vec::with_capacity(cu_seqlens.len().saturating_sub(1));
        for win in cu_seqlens.windows(2) {
            let (start, end) = (win[0], win[1]);
            let len = end - start;
            let q_slice = q
                .clone()
                .slice([start..end, 0..self.num_heads, 0..self.head_dim])
                .swap_dims(0, 1);
            let k_slice = k
                .clone()
                .slice([start..end, 0..self.num_heads, 0..self.head_dim])
                .swap_dims(0, 1);
            let v_slice = v
                .clone()
                .slice([start..end, 0..self.num_heads, 0..self.head_dim])
                .swap_dims(0, 1);

            let scores = (q_slice * scale).matmul(k_slice.swap_dims(1, 2));
            let probs = activation::softmax(scores, 2);
            let out = probs
                .matmul(v_slice)
                .swap_dims(0, 1)
                .reshape([len, embed_dim]);
            chunks.push(out);
        }

        let context = Tensor::cat(chunks, 0);
        self.proj.forward(context)
    }
}

#[derive(Module, Debug)]
pub struct QwenVisionMlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl QwenVisionMlp {
    pub fn new(embed_dim: usize, intermediate_size: usize, device: &Device) -> Self {
        Self {
            gate_proj: LinearConfig::new(embed_dim, intermediate_size)
                .with_bias(true)
                .init(device),
            up_proj: LinearConfig::new(embed_dim, intermediate_size)
                .with_bias(true)
                .init(device),
            down_proj: LinearConfig::new(intermediate_size, embed_dim)
                .with_bias(true)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let gate = activation::silu(self.gate_proj.forward(x.clone()));
        let up = self.up_proj.forward(x);
        self.down_proj.forward(gate * up)
    }
}

#[derive(Module, Debug)]
pub struct QwenVisionBlock {
    pub norm1: RmsNorm,
    pub norm2: RmsNorm,
    pub attn: QwenVisionAttention,
    pub mlp: QwenVisionMlp,
}

impl QwenVisionBlock {
    pub fn new(cfg: &QwenVisionConfig, device: &Device) -> Self {
        Self {
            norm1: RmsNormConfig::new(cfg.embed_dim)
                .with_epsilon(1e-6)
                .init(device),
            norm2: RmsNormConfig::new(cfg.embed_dim)
                .with_epsilon(1e-6)
                .init(device),
            attn: QwenVisionAttention::new(cfg.embed_dim, cfg.num_heads, device),
            mlp: QwenVisionMlp::new(cfg.embed_dim, cfg.intermediate_size, device),
        }
    }

    pub fn forward(
        &self,
        x: Tensor<2>,
        cos: Tensor<2>,
        sin: Tensor<2>,
        cu_seqlens: &[usize],
    ) -> Tensor<2> {
        let x = x.clone()
            + self
                .attn
                .forward(self.norm1.forward(x), cos, sin, cu_seqlens);
        x.clone() + self.mlp.forward(self.norm2.forward(x))
    }
}

#[derive(Module, Debug)]
pub struct QwenPatchMerger {
    pub ln_q: RmsNorm,
    pub mlp_0: Linear,
    pub mlp_2: Linear,
    #[module(skip)]
    pub merged_hidden_size: usize,
}

impl QwenPatchMerger {
    pub fn new(cfg: &QwenVisionConfig, device: &Device) -> Self {
        let merged_hidden_size = cfg.embed_dim * cfg.spatial_merge_size.pow(2);
        Self {
            ln_q: RmsNormConfig::new(cfg.embed_dim)
                .with_epsilon(1e-6)
                .init(device),
            mlp_0: LinearConfig::new(merged_hidden_size, merged_hidden_size)
                .with_bias(true)
                .init(device),
            mlp_2: LinearConfig::new(merged_hidden_size, cfg.out_hidden_size)
                .with_bias(true)
                .init(device),
            merged_hidden_size,
        }
    }

    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.ln_q.forward(x);
        let [num_tokens, _] = x.dims();
        let merged_tokens = num_tokens / 4;
        let x = x.reshape([merged_tokens, self.merged_hidden_size]);
        let x = activation::gelu(self.mlp_0.forward(x));
        self.mlp_2.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct QwenVisionTower {
    pub patch_embed: QwenPatchEmbed,
    pub blocks: Vec<QwenVisionBlock>,
    pub merger: QwenPatchMerger,
}

impl QwenVisionTower {
    pub fn new(cfg: &QwenVisionConfig, device: &Device) -> Self {
        let blocks = (0..cfg.depth)
            .map(|_| QwenVisionBlock::new(cfg, device))
            .collect();
        Self {
            patch_embed: QwenPatchEmbed::new(cfg, device),
            blocks,
            merger: QwenPatchMerger::new(cfg, device),
        }
    }

    pub fn forward(
        &self,
        flattened_patches: Tensor<2>,
        rotary_cos: Tensor<2>,
        rotary_sin: Tensor<2>,
        cu_seqlens: &[usize],
    ) -> Tensor<2> {
        let mut hidden_states = self.patch_embed.forward(flattened_patches);
        for block in &self.blocks {
            hidden_states = block.forward(
                hidden_states,
                rotary_cos.clone(),
                rotary_sin.clone(),
                cu_seqlens,
            );
        }
        self.merger.forward(hidden_states)
    }
}

// ============================================================================
// PART 3: SAFETENSORS WEIGHT LOADING & PATCHIFIER (Burn 0.22 Generic-Free)
// ============================================================================

pub fn load_clip_safetensors(
    model: &mut ClipModel,
    path: &str,
) -> Result<ApplyResult, SafetensorsStoreError> {
    let mut store = SafetensorsStore::from_file(path)
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    model.load_from(&mut store)
}

pub fn load_qwen_vision_safetensors(
    model: &mut QwenVisionTower,
    path: &str,
) -> Result<ApplyResult, SafetensorsStoreError> {
    let mut store = SafetensorsStore::from_file(path)
        .with_from_adapter(PyTorchToBurnAdapter)
        .with_key_remapping(r"^visual\.", "")
        .with_key_remapping(r"merger\.mlp\.0", "merger.mlp_0")
        .with_key_remapping(r"merger\.mlp\.2", "merger.mlp_2")
        .allow_partial(true);
    model.load_from(&mut store)
}

pub fn image_to_qwen_patches(image: Tensor<4>, patch_size: usize, merge_size: usize) -> Tensor<2> {
    let [_, c, h, w] = image.dims();
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;

    let temporal = Tensor::cat(vec![image.clone(), image], 0);

    temporal
        .reshape([
            2,
            c,
            grid_h / merge_size,
            merge_size,
            patch_size,
            grid_w / merge_size,
            merge_size,
            patch_size,
        ])
        .permute([2, 5, 3, 6, 1, 0, 4, 7])
        .reshape([grid_h * grid_w, c * 2 * patch_size * patch_size])
}
